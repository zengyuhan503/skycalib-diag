"""Image-only XRCalib dot-board detection; no appearance descriptors or rig prior.

Adaptation references:
- E6/dataset_analysis/camera_analysis_board.py: dark blobs, modal dot size,
  local fit_grid and dense-grid expansion (fit_grid retained here).
- CO-Calib board extraction/identity fixes from this workspace: adaptive local
  lattice traversal and observed hollow/solid A/B marker topology.

Neither evaluated camera intrinsics/extrinsics nor epipolar errors enter the
correspondence construction. Unknown marker identity is rejected, never guessed.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree as _cKDTree

_SYMMETRIES = [
    (rot, swap)
    for rot in [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for swap in (False, True)
]
SPECIAL_A_POINTS = {(23, 13), (22, 11), (24, 11)}


def _nn_dist(pts):
    if len(pts) < 2:
        return np.array([])
    if _cKDTree is not None and len(pts) >= 20:
        d, _ = _cKDTree(pts).query(pts, k=2)
        return d[:, 1]
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(2)
    np.fill_diagonal(d2, np.inf)
    return np.sqrt(d2.min(1))


def fit_grid(points):
    """候选点 → {(i,j): (x,y)}。峰估间距→角度直方图粗定基方向→最小二乘精修
    u,v,origin→紧阈值定序→连通性后滤剔除噪声。"""
    pts = np.asarray(points, float).reshape(-1, 2)
    n = len(pts)
    if n < 16:
        return {}
    nnd = _nn_dist(pts)
    h, e = np.histogram(nnd, bins=60)
    pi = int(np.argmax(h))
    s = 0.5 * (e[pi] + e[pi + 1])
    if s <= 0:
        return {}
    lo, hi = 0.75 * s, 1.35 * s
    if _cKDTree is not None and n >= 20:
        pr = _cKDTree(pts).query_pairs(hi, output_type="ndarray")
        if len(pr) > 0:
            dv = pts[pr[:, 1]] - pts[pr[:, 0]]
            cand = dv[np.linalg.norm(dv, axis=1) > lo]
        else:
            cand = np.zeros((0, 2))
    else:
        iu = np.triu_indices(n, 1)
        dvec = pts[iu[1]] - pts[iu[0]]
        cand = dvec[
            (np.linalg.norm(dvec, axis=1) > lo) & (np.linalg.norm(dvec, axis=1) < hi)
        ]
    if len(cand) < 8:
        return {}
    ang = np.arctan2(cand[:, 1], cand[:, 0]) % np.pi
    hist, edges = np.histogram(ang, bins=180, range=(0, np.pi))
    p1 = edges[np.argmax(hist)]

    def _suppress(hh, cb, w=20):
        hh = hh.copy()
        for k in range(-w, w + 1):
            hh[(int(cb) + k) % 180] = 0
        return hh

    p2 = edges[np.argmax(_suppress(hist, p1 / np.pi * 180))]
    u = s * np.array([np.cos(p1), np.sin(p1)])
    v = s * np.array([np.cos(p2), np.sin(p2)])
    origin = pts[np.argmin(pts[:, 0] + pts[:, 1])]

    def _assign(uu, vv, org, sp, thr):
        raw = {}
        for p in pts:
            rel = p - org
            ii, jj = int(round(rel @ uu / (sp * sp))), int(round(rel @ vv / (sp * sp)))
            if np.linalg.norm(rel - (ii * uu + jj * vv)) < thr:
                raw.setdefault((ii, jj), p)
        return raw

    u_cur, v_cur, org_cur, s_cur = u, v, origin, s
    prev_n = -1
    for _ in range(8):
        rough = _assign(u_cur, v_cur, org_cur, s_cur, 0.5 * s_cur)
        if len(rough) < 12 or len(rough) == prev_n:
            break
        prev_n = len(rough)
        iis = np.array([k[0] for k in rough])
        jjs = np.array([k[1] for k in rough])
        Pm = np.array([rough[k] for k in rough])
        A = np.column_stack([np.ones(len(Pm)), iis, jjs])
        coef, *_ = np.linalg.lstsq(A, Pm, rcond=None)
        org_cur, u_cur, v_cur = coef[0], coef[1], coef[2]
        s_cur = 0.5 * (np.linalg.norm(u_cur) + np.linalg.norm(v_cur))
    u, v, origin, s = u_cur, v_cur, org_cur, s_cur
    raw = _assign(u, v, origin, s, 0.25 * s)
    keys = set(raw.keys())
    grid = {
        (i, j): p
        for (i, j), p in raw.items()
        if any(nb in keys for nb in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)))
    }
    return grid


def _local_pitch(pts, center, tree, radius):
    """Median nearest-neighbor distance of points within `radius` of `center`."""
    idx = tree.query_ball_point(center, radius)
    if len(idx) < 4:
        return None
    sub = pts[idx]
    d = _nn_dist_local(sub)
    return float(np.median(d)) if len(d) else None


def _nn_dist_local(pts):
    return _nn_dist(pts)


def _seed_basis(pts, p0, pitch, tree):
    """Two near-orthogonal lattice basis vectors at p0 from local NN pairs."""
    dloc = np.linalg.norm(pts - p0, axis=1)
    loc = pts[dloc < 6 * pitch]
    if len(loc) < 8:
        return None
    if _cKDTree is None:
        return None
    # 1.2*pitch keeps true lattice edges (~pitch) but rejects cell diagonals
    # (~1.41*pitch), which under perspective compression leak below 1.4*pitch
    # and can outvote the true second axis (SC038 rgb views: a 47° diagonal
    # peak beat the split horizontal votes, collapsing the crawl).
    pr = _cKDTree(loc).query_pairs(1.2 * pitch, output_type="ndarray")
    if len(pr) == 0:
        return None
    dv = loc[pr[:, 1]] - loc[pr[:, 0]]
    cand = dv[np.linalg.norm(dv, axis=1) > 0.7 * pitch]
    if len(cand) < 8:
        return None
    ang = np.arctan2(cand[:, 1], cand[:, 0]) % np.pi
    hist, edges = np.histogram(ang, bins=180, range=(0, np.pi))
    smooth = np.convolve(np.r_[hist, hist, hist], np.ones(3) / 3, mode="same")[180:360]
    i1 = int(np.argmax(smooth))
    dist = np.abs(np.arange(180) - i1)
    dist = np.minimum(dist, 180 - dist)
    # Prefer a near-orthogonal second axis; only fall back to the old
    # any-direction pick when no orthogonal bin has votes.
    ortho = np.abs(dist - 90) <= 20
    if smooth[ortho].sum() > 0:
        i2 = int(np.argmax(np.where(ortho, smooth, -1)))
    else:
        i2 = int(np.argmax(np.where(dist > 20, smooth, -1)))
    u = pitch * np.array([np.cos(edges[i1]), np.sin(edges[i1])])
    v = pitch * np.array([np.cos(edges[i2]), np.sin(edges[i2])])
    return u, v


def _crawl_lattice(pts, p0, u, v, tree, pitch):
    """BFS over the lattice from p0. Each step predicts the neighbor from the
    CURRENT node's local edge vector (re-estimated from already-mapped neighbors),
    so perspective pitch gradients don't accumulate error. Returns {(i,j): px}."""
    from collections import deque

    pos_of = {(0, 0): tuple(p0)}
    key_of = {tuple(p0): (0, 0)}
    q = deque([(0, 0)])
    visited = set()
    tol = 0.4 * pitch
    # local edge direction refinement: use the median measured vector to an
    # already-mapped neighbor when available, else the seed basis.
    while q:
        k = q.popleft()
        if k in visited:
            continue
        visited.add(k)
        base = np.array(pos_of[k])
        for dk, vec in (((1, 0), u), ((-1, 0), -u), ((0, 1), v), ((0, -1), -v)):
            nk = (k[0] + dk[0], k[1] + dk[1])
            if nk in pos_of:
                continue
            # refine the step using the already-mapped neighbor on the far side
            opp = (k[0] - dk[0], k[1] - dk[1])
            step = vec
            if opp in pos_of:
                step = (base - np.array(pos_of[opp])) / 1.0
                # half-step: base->opp spans one cell already; step is one cell
            pred = base + step
            dd, jj = tree.query(pred, k=1)
            if dd < tol:
                pt = tuple(pts[jj])
                if pt in key_of and key_of[pt] != nk:
                    continue
                pos_of[nk] = pt
                key_of[pt] = nk
                q.append(nk)
    return {k: np.array(p) for k, p in pos_of.items()}


def _apex_line_index(grid, apex_px):
    """Integer (i,j) lattice index of `apex_px` against `grid`.

    LOCAL affine fit of the crawl nodes nearest the apex (radius ~3 cells):
    the real e2 panels are mildly curved so a global affine or whole-line
    median carries ~2 cells of drift, while the local fit is sub-0.1-cell
    accurate (the apex blob centroid sits on its lattice node: measured
    fractional indices within 0.02 of integers across frames). Falls back to
    the line-median estimate, then to the nearest node, when too few nodes
    surround the apex."""
    apex = np.asarray(apex_px, float)
    keys = np.array(sorted(grid.keys()))
    pts = np.array([grid[tuple(k)] for k in keys], float)
    d = np.linalg.norm(pts - apex, axis=1)
    if len(keys) >= 2:
        pitch = float(np.median(_nn_dist_local(pts)))
        sel = d < 3.2 * pitch
        if int(sel.sum()) >= 8:
            a_mat = np.c_[keys[sel], np.ones(int(sel.sum()))]
            sol, *_ = np.linalg.lstsq(a_mat, pts[sel], rcond=None)
            m = np.c_[sol[0], sol[1]]
            if abs(np.linalg.det(m)) > 1e-9:
                fi = np.linalg.solve(m, apex - sol[2])
                return (int(round(fi[0])), int(round(fi[1])))
    is_ = sorted({k[0] for k in grid})
    js = sorted({k[1] for k in grid})
    ests_i, ests_j = [], []
    for i in is_:
        line = np.array([grid[(i, j)] for j in js if (i, j) in grid], float)
        if len(line) < 2:
            continue
        u = line[-1] - line[0]
        uu = float(u @ u)
        if uu <= 0:
            continue
        js_line = [j for j in js if (i, j) in grid]
        t = float((apex - line[0]) @ u) / uu
        ests_j.append(js_line[0] + t * (js_line[-1] - js_line[0]))
    for j in js:
        line = np.array([grid[(i, j)] for i in is_ if (i, j) in grid], float)
        if len(line) < 2:
            continue
        u = line[-1] - line[0]
        uu = float(u @ u)
        if uu <= 0:
            continue
        is_line = [i for i in is_ if (i, j) in grid]
        t = float((apex - line[0]) @ u) / uu
        ests_i.append(is_line[0] + t * (is_line[-1] - is_line[0]))
    if not ests_i or not ests_j:
        return tuple(keys[int(d.argmin())])
    return (int(round(float(np.median(ests_i)))), int(round(float(np.median(ests_j)))))


def marker_layout_evidence(gray, grid, apex_local):
    """Recognize the official A/B three-marker layout on a local lattice.

    The unique apex is at (i,j), and the equal pair at (i±1,j−2).
    A has a hollow apex and two solids; B has a solid apex and two hollows.
    Search a one-cell anchor correction because a lone solid B marker was
    previously mistaken for the pair midpoint. Return ALL tied symmetries.
    """
    import cv2

    origin = np.asarray(apex_local, float)
    near = [
        (np.asarray(k, float) - origin, np.asarray(p, float))
        for k, p in grid.items()
        if np.max(np.abs(np.asarray(k) - origin)) <= 4
    ]
    if len(near) < 12:
        return None
    design = np.array([np.r_[k, 1.0] for k, p in near])
    affine = np.linalg.lstsq(design, np.array([p for k, p in near]), rcond=None)[0]
    angles = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
    annulus = np.c_[np.cos(angles), np.sin(angles)] * 0.33
    center = np.array(
        [[0.0, 0.0], [0.07, 0.0], [-0.07, 0.0], [0.0, 0.07], [0.0, -0.07]]
    )
    background = np.array([[0.48, 0.48], [0.48, -0.48], [-0.48, 0.48], [-0.48, -0.48]])

    def photometry(local):
        offsets = np.vstack([center, annulus, background]) + local
        pixels = np.c_[offsets, np.ones(len(offsets))] @ affine
        if (
            pixels[:, 0].min() < 1
            or pixels[:, 1].min() < 1
            or pixels[:, 0].max() >= gray.shape[1] - 1
            or pixels[:, 1].max() >= gray.shape[0] - 1
        ):
            return None
        values = (
            cv2.remap(
                gray,
                pixels[:, 0].astype(np.float32).reshape(1, -1),
                pixels[:, 1].astype(np.float32).reshape(1, -1),
                cv2.INTER_LINEAR,
            )
            .ravel()
            .astype(float)
        )
        return (
            float(np.mean(values[: len(center)])),
            float(np.median(values[len(center) : len(center) + len(annulus)])),
            float(np.median(values[-len(background) :])),
        )

    evidence = {}
    for di in (-2, -1, 0, 1, 2):
        for dj in (-2, -1, 0, 1, 2):
            anchor = np.array([di, dj], float)
            for rot, swap in _SYMMETRIES:
                M = np.diag(rot) if not swap else np.array([[0, rot[0]], [rot[1], 0]])
                keypoints = [
                    anchor + M.T @ np.array(d, float)
                    for d in [(-1, -2), (1, -2), (0, 0)]
                ]
                data = [photometry(point) for point in keypoints]
                if any(value is None for value in data):
                    continue
                intensity = np.array(data)
                large = intensity[:, 2] - intensity[:, 1]
                if np.min(large) < 12.0:
                    continue
                for board_type, holes in [
                    ("A", np.array([False, False, True])),
                    ("B", np.array([True, True, False])),
                ]:
                    signature = np.where(
                        holes,
                        intensity[:, 0] - intensity[:, 1],
                        intensity[:, 2] - intensity[:, 0],
                    )
                    if np.min(signature) < 10.0:
                        continue
                    score = float(np.mean(large) + np.mean(signature))
                    evidence[(di, dj, rot, swap, board_type)] = score
    if not evidence:
        return None
    best = max(evidence.values())
    winners = [(key, score) for key, score in evidence.items() if score >= best - 8.0]
    anchor_type = max(winners, key=lambda v: v[1])[0]
    di, dj, _, _, board_type = anchor_type
    symmetries = [
        (key[2], key[3])
        for key, score in winners
        if key[:2] == (di, dj) and key[4] == board_type
    ]
    local = origin + np.array([di, dj])
    pixel = np.r_[np.array([di, dj]), 1.0] @ affine
    return dict(
        apex_local=tuple(int(v) for v in local),
        apex_px=tuple(pixel),
        candidates=symmetries,
        board_type=board_type,
        score=best,
    )


def local_measurement_quality(
    points,
    confidence,
    point_id,
    *,
    cols=24,
    max_deviation_px=0.75,
    max_neighbour_median_px=0.25,
    min_neighbours=12,
    max_condition=1000.0,
    special_points=None,
):
    special_points = SPECIAL_A_POINTS if special_points is None else special_points
    points = np.asarray(points, float)
    confidence = np.asarray(confidence)
    ij = np.array(divmod(int(point_id), cols))
    valid = np.isfinite(points).all(axis=1) & (confidence > 0)
    ids = np.flatnonzero(valid)
    coords = np.array([divmod(int(i), cols) for i in ids])
    delta = coords - ij
    mask = (
        (np.max(np.abs(delta), axis=1) <= 3)
        & (ids != point_id)
        & np.array([tuple(p) not in special_points for p in coords])
    )
    d = delta[mask]
    pixels = points[ids[mask]]
    result = dict(
        accepted=False,
        neighbours=len(d),
        deviation_px=None,
        neighbour_median_fit_px=None,
        condition=None,
        reason="",
    )
    if not valid[point_id] or len(d) < min_neighbours:
        result["reason"] = "insufficient_local_support"
        return result
    design = np.column_stack(
        [
            np.ones(len(d)),
            d[:, 0],
            d[:, 1],
            d[:, 0] ** 2,
            d[:, 0] * d[:, 1],
            d[:, 1] ** 2,
        ]
    )
    condition = float(np.linalg.cond(design))
    result["condition"] = condition if np.isfinite(condition) else None
    if np.linalg.matrix_rank(design) < 6 or condition > max_condition:
        result["reason"] = "degenerate_local_support"
        return result
    weights = np.ones(len(d))
    coefficients = None
    # Huber IRLS shared by u/v; reject bad neighbours without moving the sample.
    for _ in range(6):
        scale = np.sqrt(weights)[:, None]
        coefficients = np.linalg.lstsq(design * scale, pixels * scale, rcond=None)[0]
        residual = np.linalg.norm(design @ coefficients - pixels, axis=1)
        weights = np.minimum(1.0, 0.25 / np.maximum(residual, 1e-12))
    median = float(np.median(np.linalg.norm(design @ coefficients - pixels, axis=1)))
    deviation = float(np.linalg.norm(points[point_id] - coefficients[0]))
    result.update(deviation_px=deviation, neighbour_median_fit_px=median)
    if median > max_neighbour_median_px:
        result["reason"] = "inconsistent_neighbour_geometry"
    elif deviation > max_deviation_px:
        result["reason"] = "sample_disagrees_with_local_grid"
    else:
        result.update(accepted=True, reason="accepted")
    return result


def _hollow_centres(gray):
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    centres = []
    for i, contour in enumerate(contours):
        child = hierarchy[0, i, 2]
        if child < 0 or len(contour) < 5:
            continue
        area = cv2.contourArea(contour)
        if area <= 0:
            continue
        hole = cv2.contourArea(contours[child])
        if 35 < area < 12000 and 0.08 < hole / area < 0.8:
            centres.append(np.array(cv2.fitEllipse(contour)[0]))
    return centres


def detect_boards(gray, *, rows=48, cols=24, apex=(23, 13), min_points=25):
    """Detect marked A/B boards independently in one raw logical-camera image.

    Lattice coordinates are local until the observed three-marker pattern is
    identified. Both long-axis reflection candidates are retained for stereo
    image-direction alignment; the marker itself cannot decide that reflection.
    """
    up = 2.0 if gray.shape[1] <= 700 else 1.0
    if up != 1:
        gray = cv2.resize(gray, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold, params.maxThreshold, params.thresholdStep = 10, 220, 25
    params.filterByColor, params.blobColor = True, 0
    params.filterByArea, params.minArea, params.maxArea = True, 6, 12000
    params.filterByCircularity, params.minCircularity = True, 0.5
    params.filterByConvexity = False
    params.filterByInertia, params.minInertiaRatio = True, 0.35
    blobs = cv2.SimpleBlobDetector_create(params).detect(gray)
    audit = dict(raw_blobs=len(blobs), boards=[], image_scale=up, rejected_identity=0,
                 stages=dict(), failure_reason=None)
    stages = audit["stages"]
    if len(blobs) < min_points:
        audit["failure_reason"] = "insufficient_raw_blobs"
        return [], audit
    pts = np.array([p.pt for p in blobs])
    sizes = np.array([p.size for p in blobs])
    median = np.median(sizes)
    hist, edges = np.histogram(sizes[sizes < median * 4 + 1], bins=40)
    peak = int(np.argmax(hist))
    dot_size = float((edges[peak] + edges[peak + 1]) * 0.5)
    normal = pts[(sizes >= 0.6 * dot_size) & (sizes <= 1.5 * dot_size)]
    stages["normal_dots"] = len(normal)
    stages["modal_dot_size_px"] = dot_size / up
    if len(normal) < min_points:
        audit["failure_reason"] = "insufficient_size_filtered_dots"
        return [], audit
    tree = _cKDTree(normal)
    seeds = _hollow_centres(gray)
    big = sorted(
        [p for p in blobs if 1.5 * dot_size < p.size < 6 * dot_size],
        key=lambda p: -p.size,
    )
    seeds.extend(np.array(p.pt) for p in big[:32])
    # Spatially deduplicate seeds so nested contours cannot consume the budget.
    unique_seeds = []
    for seed in seeds:
        if all(np.linalg.norm(seed-old) > max(2.0, dot_size * 0.5) for old in unique_seeds):
            unique_seeds.append(seed)
    seeds = unique_seeds
    stages.update(candidate_seeds=len(seeds), attempted_seeds=min(len(seeds), 96),
                  pitch_failures=0, basis_failures=0, small_lattices=0,
                  marker_attempts=0, degenerate_marker_geometry=0)
    boards = []
    for seed in seeds[:96]:
        if any(
            np.linalg.norm(seed - b["apex_px"] * up) < 1.5 * b["pitch"] * up
            for b in boards
        ):
            continue
        _, index = tree.query(seed)
        start = normal[index]
        pitch = _local_pitch(normal, start, tree, radius=max(80.0, 8 * dot_size))
        if pitch is None or pitch <= 0:
            stages["pitch_failures"] += 1
            continue
        local = normal[
            np.linalg.norm(normal - start, axis=1) < max(175.0, 18 * dot_size)
        ]
        seed_grid = fit_grid(local)
        basis = None
        if len(seed_grid) >= min_points:
            keys = np.array(list(seed_grid))
            pixels = np.array(list(seed_grid.values()))
            coef = np.linalg.lstsq(np.c_[np.ones(len(keys)), keys], pixels, rcond=None)[
                0
            ]
            candidate = (coef[1], coef[2])
            if all(0.65 * pitch < np.linalg.norm(v) < 1.5 * pitch for v in candidate):
                basis = candidate
        if basis is None:
            basis = _seed_basis(normal, start, pitch, tree)
        if basis is None:
            stages["basis_failures"] += 1
            continue
        grid = _crawl_lattice(normal, start, *basis, tree, pitch)
        if len(grid) < min_points:
            stages["small_lattices"] += 1
            continue
        stages["marker_attempts"] += 1
        local_apex = _apex_line_index(grid, seed)
        marker = marker_layout_evidence(gray, grid, local_apex)
        if marker is None:
            audit["rejected_identity"] += 1
            continue
        anchor = np.array(marker["apex_local"])
        nearby = [
            (np.array(k) - anchor, np.array(p))
            for k, p in grid.items()
            if np.max(abs(np.array(k) - anchor)) <= 3
        ]
        if len(nearby) < 8:
            stages["degenerate_marker_geometry"] += 1
            continue
        affine = np.linalg.lstsq(
            np.array([np.r_[k, 1.0] for k, p in nearby]),
            np.array([p for k, p in nearby]),
            rcond=None,
        )[0]
        image_basis = affine[:2].T
        if np.linalg.matrix_rank(image_basis) < 2 or np.linalg.cond(image_basis) > 20:
            continue
        candidates = []
        for rot, swap in marker["candidates"]:
            matrix = np.diag(rot) if not swap else np.array([[0, rot[0]], [rot[1], 0]])
            absolute = {}
            for key, pixel in grid.items():
                coord = np.array(apex) + matrix @ (np.array(key) - anchor)
                i, j = map(int, coord)
                if (
                    0 <= i < rows
                    and 0 <= j < cols
                    and (i, j)
                    not in {
                        apex,
                        (apex[0] - 1, apex[1] - 2),
                        (apex[0] + 1, apex[1] - 2),
                    }
                ):
                    absolute[(i, j)] = np.asarray(pixel) / up
            if len(absolute) < min_points:
                continue
            axes = affine[:2].T @ matrix.T
            candidates.append(
                dict(
                    grid=absolute,
                    axis_i=axes[:, 0] / np.linalg.norm(axes[:, 0]),
                    axis_j=axes[:, 1] / np.linalg.norm(axes[:, 1]),
                )
            )
        if not candidates:
            continue
        board = dict(
            identity=marker["board_type"],
            score=float(marker["score"]),
            apex_px=np.array(marker["apex_px"]) / up,
            pitch=pitch / up,
            candidates=candidates,
        )
        current = np.array(list(candidates[0]["grid"].values()))
        duplicate = None
        for index, old in enumerate(boards):
            previous = np.array(list(old["candidates"][0]["grid"].values()))
            distance = _cKDTree(previous).query(current)[0]
            if np.count_nonzero(
                distance < 0.3 * min(board["pitch"], old["pitch"])
            ) > 0.5 * min(len(previous), len(current)):
                duplicate = index
                break
        if duplicate is None:
            boards.append(board)
        elif board["score"] > boards[duplicate]["score"]:
            boards[duplicate] = board
    audit["boards"] = [
        dict(
            identity=b["identity"],
            marker_score=b["score"],
            apex_px=b["apex_px"].tolist(),
            points=max(len(c["grid"]) for c in b["candidates"]),
            reflection_candidates=len(b["candidates"]),
        )
        for b in boards
    ]
    if not boards:
        audit["failure_reason"] = (
            "marker_identity_unresolved" if audit["rejected_identity"] else
            "no_marker_seeds" if not seeds else "lattice_recovery_failed")
    return boards, audit


def match_board_points(
    left_image,
    right_image,
    *,
    rows=48,
    cols=24,
    apex=(23, 13),
    min_points=25,
    max_points=400,
    board_type="any",
    max_axis_angle_deg=30.0,
    local_quality=True,
):
    """Same marker identity + same grid ID; no evaluated rig or E is supplied."""
    left, la = detect_boards(
        left_image, rows=rows, cols=cols, apex=apex, min_points=min_points
    )
    right, ra = detect_boards(
        right_image, rows=rows, cols=cols, apex=apex, min_points=min_points
    )
    audit = dict(
        method="marked_dot_board",
        left=la,
        right=ra,
        matched_boards=[],
        rejected=[],
        calibration_used_for_correspondences=False,
        local_image_quality=local_quality,
    )
    pairs = []
    for identity in ["A", "B"]:
        if board_type not in ["any", identity]:
            continue
        lb = [b for b in left if b["identity"] == identity]
        rb = [b for b in right if b["identity"] == identity]
        if not lb or not rb:
            continue
        if len(lb) != 1 or len(rb) != 1:
            audit["rejected"].append(
                dict(
                    identity=identity,
                    reason="ambiguous_multiple_boards_of_same_identity",
                )
            )
            continue
        l, r = lb[0], rb[0]
        # Choose a stable image direction on the left, then align the right to it.
        # This resolves the isosceles-marker reflection for near-parallel RGB eyes
        # without consulting the evaluated extrinsic matrix or epipolar residual.
        lc = max(
            l["candidates"], key=lambda c: c["axis_i"][int(np.argmax(abs(c["axis_i"])))]
        )
        scores = sorted(
            [
                (float(lc["axis_i"] @ c["axis_i"] + lc["axis_j"] @ c["axis_j"]), i, c)
                for i, c in enumerate(r["candidates"])
            ],
            key=lambda p: p[0],
            reverse=True,
        )
        rc = scores[0][2]
        limit = np.cos(np.deg2rad(max_axis_angle_deg))
        if min(lc["axis_i"] @ rc["axis_i"], lc["axis_j"] @ rc["axis_j"]) < limit or (
            len(scores) > 1 and scores[0][0] - scores[1][0] < 0.2
        ):
            audit["rejected"].append(
                dict(identity=identity, reason="ambiguous_image_axis_alignment")
            )
            continue
        common = sorted(set(lc["grid"]) & set(rc["grid"]))
        if len(common) < min_points:
            continue
        arrays = []
        for candidate in [lc, rc]:
            p = np.full((rows * cols, 2), np.nan)
            conf = np.zeros(rows * cols)
            for (i, j), xy in candidate["grid"].items():
                p[i * cols + j] = xy
                conf[i * cols + j] = 1
            arrays.append((p, conf))
        common_total = len(common)
        cap = max_points // max(
            1, len(set(b["identity"] for b in left) & set(b["identity"] for b in right))
        )
        cap = max(min_points, cap)
        if len(common) > cap:
            common = [
                common[i] for i in np.linspace(0, len(common) - 1, cap, dtype=int)
            ]
        kept = []
        quality_rejections = []
        for i, j in common:
            if local_quality:
                checks = [
                    local_measurement_quality(
                        p,
                        confidence,
                        i * cols + j,
                        cols=cols,
                        special_points={
                            apex,
                            (apex[0] - 1, apex[1] - 2),
                            (apex[0] + 1, apex[1] - 2),
                        },
                    )
                    for p, confidence in arrays
                ]
                if not all(c["accepted"] for c in checks):
                    quality_rejections.append(
                        dict(
                            grid_i=i,
                            grid_j=j,
                            left=checks[0],
                            right=checks[1],
                            left_pixel=lc["grid"][(i, j)].tolist(),
                            right_pixel=rc["grid"][(i, j)].tolist(),
                        )
                    )
                    continue
            kept.append((i, j))
        audit["matched_boards"].append(
            dict(
                identity=identity,
                common_points=common_total,
                sampled_points=len(common),
                kept_points=len(kept),
                image_axis_score=scores[0][0],
                quality_rejections=quality_rejections,
            )
        )
        pairs.extend((lc["grid"][k], rc["grid"][k], identity, k[0], k[1]) for k in kept)
    if len(pairs) > max_points:
        pairs = [
            pairs[i] for i in np.linspace(0, len(pairs) - 1, max_points, dtype=int)
        ]
    audit["matched_points"] = len(pairs)
    pl = np.array([p[0] for p in pairs], float).reshape(-1, 2)
    pr = np.array([p[1] for p in pairs], float).reshape(-1, 2)
    audit["_visualization"] = {
        side: [
            dict(
                identity=b["identity"],
                apex_px=b["apex_px"].tolist(),
                pixels=np.asarray(list(b["candidates"][0]["grid"].values())).tolist(),
            )
            for b in boards
        ]
        for side, boards in [("left", left), ("right", right)]
    }
    audit["_visualization"]["rejected"] = [
        r
        for board in audit["matched_boards"]
        for r in board.get("quality_rejections", [])
    ]
    return pl, pr, [(p[2], p[3], p[4]) for p in pairs], audit
