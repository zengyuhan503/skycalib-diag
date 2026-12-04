#!/usr/bin/env python3
"""Evaluate frozen xrcalib RGB geometry on QVR images, in original-image pixels.

Discovery follows MetaInfo.xml logical camera names, not CameraN directories.
Marked dot-board topology establishes correspondences without the evaluated rig.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
import tempfile
import base64
import time
import re
import bisect
import csv
from dataclasses import dataclass
import html
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


@dataclass
class Stream:
    name: str
    meta: Path
    roi: tuple[int, int, int, int]
    image_size: tuple[int, int]
    frames: list[tuple[int, Path, int, int]]  # ns, path, exposure ns, RS skew ns


def discover_streams(dataset):
    """Group named logical cameras by capture, including horizontal packed streams."""
    captures = {}
    for meta in sorted(Path(dataset).rglob("MetaInfo.xml")):
        root = ET.parse(meta).getroot()
        info = root.find("CameraInfo")
        if info is None:
            continue
        cameras = list(info.findall("Camera"))
        width, height = int(info.get("width")), int(info.get("height"))
        if sum(int(c.get("width")) for c in cameras) != width:
            raise ValueError(f"Unsupported CameraInfo packing: {meta}")
        frames = sorted(
            (
                int(f.get("timestamp")),
                meta.parent / f.get("filename"),
                int(f.get("exposureNs", "0")),
                int(f.get("rollingShutterSkewNs", "0")),
            )
            for f in root.iter("Frame")
        )
        group = captures.setdefault(meta.parent.parent, {})
        x = 0
        for camera in cameras:
            name = camera.get("name")
            w, h = int(camera.get("width")), int(camera.get("height"))
            if not name or name in group or h != height:
                raise ValueError(
                    f"Ambiguous camera name or unsupported packing: {meta}"
                )
            group[name] = Stream(name, meta, (x, 0, w, h), (width, height), frames)
            x += w
    if not captures:
        raise ValueError(f"No QVR CameraInfo/Frameset metadata found under {dataset}")
    return captures


def choose_cameras(calibration_names, captures, left=None, right=None):
    available = set(calibration_names) & {
        name for group in captures.values() for name in group
    }

    def choose(explicit, side):
        if explicit:
            if explicit not in available:
                raise ValueError(
                    f"{explicit!r} is not present in BOTH XML and capture metadata"
                )
            return explicit
        candidates = [
            n
            for n in sorted(available)
            if ("rgb" in n.lower() or "color" in n.lower()) and side in n.lower()
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"Cannot uniquely identify RGB {side}: {candidates}; "
                f"available={sorted(available)}. Specify --{side}-camera."
            )
        return candidates[0]

    a, b = choose(left, "left"), choose(right, "right")
    if a == b:
        raise ValueError("Left and right cameras must be different")
    groups = [(path, g) for path, g in captures.items() if a in g and b in g]
    if len(groups) != 1:
        raise ValueError(
            f"Expected one capture containing both cameras; found "
            f"{[str(p) for p, _ in groups]}. Pass that capture as --dataset."
        )
    path, group = groups[0]
    return path, group[a], group[b]


def pair_frames(left, right, tolerance_ns, left_offset_ns=0, right_offset_ns=0):
    """Closest-first one-to-one timestamp pairing; retain original timestamps."""
    times = [f[0] + right_offset_ns for f in right]
    edges = []
    for i, frame in enumerate(left):
        timestamp = frame[0] + left_offset_ns
        lo = bisect.bisect_left(times, timestamp - tolerance_ns)
        hi = bisect.bisect_right(times, timestamp + tolerance_ns)
        edges.extend((abs(times[j] - timestamp), i, j) for j in range(lo, hi))
    used_left, used_right, pairs = set(), set(), []
    for gap, i, j in sorted(edges):
        if i not in used_left and j not in used_right:
            pairs.append((left[i], right[j], gap))
            used_left.add(i)
            used_right.add(j)
    return sorted(pairs, key=lambda pair: pair[0][0])


def read_image(stream, frame, expected_size):
    # np.fromfile + imdecode：Windows 下 cv2.imread 不支持非 ASCII（中文）路径
    try:
        image = cv2.imdecode(np.fromfile(str(frame[1]), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        image = None
    if image is None:
        raise ValueError(f"Cannot read image: {frame[1]}")
    if image.shape[1::-1] != stream.image_size:
        raise ValueError(f"Image/metadata size mismatch: {frame[1]}")
    x, y, w, h = stream.roi
    image = image[y : y + h, x : x + w]
    if (w, h) != tuple(int(v) for v in expected_size):
        raise ValueError(
            f"{stream.name}: actual {(w,h)} != calibration {expected_size}; "
            "supply calibration for this image size; no implicit resizing"
        )
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.dtype != np.uint8:
        raise ValueError(
            f"{frame[1]}: unsupported {image.dtype}; convert with a known sensor transfer function"
        )
    return image


def load_correspondences(path):
    """Trusted same-physical-point pairs, original pixels and raw QVR ns."""
    groups = {}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "left_timestamp_ns",
            "right_timestamp_ns",
            "u_left",
            "v_left",
            "u_right",
            "v_right",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Correspondence CSV requires {sorted(required)}")
        for row in reader:
            key = (int(row["left_timestamp_ns"]), int(row["right_timestamp_ns"]))
            point = [
                float(row[field])
                for field in ["u_left", "v_left", "u_right", "v_right"]
            ]
            if not np.isfinite(point).all():
                raise ValueError("Non-finite input correspondence")
            groups.setdefault(key, []).append(point)
    if not groups:
        raise ValueError("Correspondence CSV is empty")
    return {key: np.asarray(points, float) for key, points in groups.items()}


def relative_geometry(left, right):
    """SDK extrinsics map reference -> camera. Return left -> right R,t,E."""
    a, b = left.camera_extrinsics_lc, right.camera_extrinsics_lc
    rotation = b["R"] @ a["R"].T
    translation = np.asarray(b["t"]).reshape(3) - rotation @ np.asarray(a["t"]).reshape(
        3
    )
    baseline = np.linalg.norm(translation)
    if not np.isfinite(baseline) or baseline < 1e-9:
        raise ValueError("RGB baseline is zero or non-finite")
    t = translation / baseline  # epipolar geometry must not depend on baseline scale
    skew = np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])
    return rotation, translation, skew @ rotation


def consistent_unproject(camera, pixel, tolerance_px=0.001):
    """Invert the fixed full model and verify its declared forward domain.

    SDK inverse iterations can stop with a finite ray whose forward projection
    is invalid or not sufficiently accurate. Refine ray x/y only, never camera
    parameters, and retain the original measured pixel unchanged.
    """
    pixel = np.asarray(pixel, float)
    ray = camera.try_unproject_from_pixel(pixel)
    if ray is None:
        return None
    ray = np.asarray(ray, float)
    if not np.isfinite(ray).all() or ray[2] <= 0:
        return None
    ray = ray / ray[2]
    for _ in range(5):
        predicted = np.asarray(camera.project_local_to_pixel(ray[None, :]), float)[0]
        if not np.isfinite(predicted).all():
            return None
        residual = predicted - pixel
        if np.linalg.norm(residual) <= tolerance_px:
            return ray
        columns = []
        for axis in range(2):
            step = np.zeros(3)
            step[axis] = 1e-6
            a = np.asarray(camera.project_local_to_pixel((ray + step)[None, :]), float)[
                0
            ]
            b = np.asarray(camera.project_local_to_pixel((ray - step)[None, :]), float)[
                0
            ]
            if not np.isfinite([a, b]).all():
                return None
            columns.append((a - b) / 2e-6)
        jacobian = np.column_stack(columns)
        if np.linalg.cond(jacobian) > 1e10:
            return None
        ray[:2] -= np.linalg.solve(jacobian, residual)
    return None


def ray_and_jacobian(camera, pixel, step=0.25):
    """SDK full-model ray (3,), d(ray)/d(original pixel) (3,2)."""
    try:
        ray = consistent_unproject(camera, np.asarray(pixel, float))
        if ray is None:
            return None
        ray = np.asarray(ray, float)
        columns = []
        for delta in [np.array([step, 0.0]), np.array([0.0, step])]:
            a = consistent_unproject(camera, pixel + delta)
            b = consistent_unproject(camera, pixel - delta)
            if a is None or b is None:
                return None
            columns.append((np.asarray(a) - np.asarray(b)) / (2 * step))
        jacobian = np.column_stack(columns)
        if not np.isfinite(ray).all() or not np.isfinite(jacobian).all():
            return None
        return ray, jacobian
    except (ValueError, ArithmeticError, AssertionError):
        return None


def epipolar_errors(left_camera, right_camera, left_pixels, right_pixels, essential):
    """First-order symmetric RMS point-to-epipolar-curve distance, native px.

    g=bR.T E bL; dL=|g|/||d g/d uL||, dR=|g|/||d g/d uR||.
    Return sqrt((dL²+dR²)/2). For parallel equal pinholes this equals |vR-vL|.
    This is NOT unscaled essential residual or joint-correction Sampson distance.
    """
    errors = np.full(len(left_pixels), np.nan)
    for i, (pl, pr) in enumerate(zip(left_pixels, right_pixels)):
        left, right = ray_and_jacobian(left_camera, pl), ray_and_jacobian(
            right_camera, pr
        )
        if left is None or right is None:
            continue
        bl, jl = left
        br, jr = right
        g = float(br @ essential @ bl)
        nl = np.linalg.norm(jl.T @ essential.T @ br)
        nr = np.linalg.norm(jr.T @ essential @ bl)
        if min(nl, nr) < 1e-12 or not np.isfinite([nl, nr, g]).all():
            continue
        errors[i] = abs(g) * np.sqrt(0.5 * (1 / nl**2 + 1 / nr**2))
    return errors


def summarize(errors, threshold):
    values = np.asarray(errors, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(
            count=0,
            median_px=None,
            p95_px=None,
            max_px=None,
            rms_px=None,
            below_threshold_count=0,
            below_threshold_percent=None,
        )
    return dict(
        count=len(values),
        median_px=float(np.median(values)),
        p95_px=float(np.percentile(values, 95)),
        max_px=float(values.max()),
        rms_px=float(np.sqrt(np.mean(values**2))),
        below_threshold_count=int(np.count_nonzero(values < threshold)),
        below_threshold_percent=float(100 * np.mean(values < threshold)),
    )


def annotate_calibration_xml(path, summary, expected_sha256):
    """Atomically add a PASS-only comment; preserve all other XML bytes.

    A non-PASS run never changes or removes any previous annotation. The first
    annotated input is retained in .rgb_epipolar.bak without overwriting it.
    """
    if summary["status"] != "PASS":
        return False
    path = Path(path).resolve()
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != expected_sha256:
        raise ValueError("Calibration XML changed during evaluation; refusing annotation")
    newline = b"\r\n" if b"\r\n" in original else b"\n"
    pattern = rb"<!-- rgb_epipolar_check_begin\r?\n.*?rgb_epipolar_check_end -->"
    blocks = list(re.finditer(pattern, original, re.S))
    if len(blocks) > 1 or (not blocks and (
        b"rgb_epipolar_check_begin" in original or b"rgb_epipolar_check_end" in original
    )):
        raise ValueError("Malformed or duplicate rgb_epipolar annotation")
    fields = dict(
        schema_version=1,
        checked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        tool_version="2026-11-14-pass-xml",
        status="PASS",
        camera_left=summary["cameras"]["left"],
        camera_right=summary["cameras"]["right"],
        median_px=summary["statistics"]["median_px"],
        p95_px=summary["statistics"]["p95_px"],
        max_px=summary["statistics"]["max_px"],
        evaluated_frames=summary["evaluated_frames"],
        valid_frames=summary["coverage_eligible_frames"],
        valid_points=summary["statistics"]["count"],
    )
    lines = ["<!-- rgb_epipolar_check_begin"]
    for key, value in fields.items():
        text = format(value, ".6f") if isinstance(value, float) else str(value)
        if "--" in text or "\n" in text or "\r" in text:
            raise ValueError("Unsafe XML comment value")
        lines.append(f"{key}={text}")
    lines.append("rgb_epipolar_check_end -->")
    comment = newline.join(line.encode("utf-8") for line in lines)
    if blocks:
        block = blocks[0]
        updated = original[:block.start()] + comment + original[block.end():]
    else:
        updated = original + (b"" if original.endswith(b"\n") else newline) + comment + newline
    ET.fromstring(updated)  # Validate without serializing vendor XML/comments.
    backup = path.with_name(path.name + ".rgb_epipolar.bak")
    try:
        with backup.open("xb") as stream:
            stream.write(original)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        pass
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, path.stat().st_mode & 0o7777)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError("Calibration XML changed before replacement; refusing annotation")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return True


def scan_order(count, batch_size):
    """Time-stratified batches without duplicates; independent of rig and error."""
    remaining = list(range(count))
    result = []
    while remaining:
        positions = np.linspace(0, len(remaining) - 1, min(batch_size, len(remaining)), dtype=int)
        chosen = {remaining[int(i)] for i in positions}
        result.extend(remaining[int(i)] for i in positions)
        remaining = [i for i in remaining if i not in chosen]
    return result


def verdict(stats, frame_count, raw_count, args):
    if (
        frame_count < args.min_frames
        or stats["count"] < args.min_points
        or stats["count"] / max(raw_count, 1) < args.min_valid_fraction
    ):
        return "INSUFFICIENT_DATA"
    if args.pass_stat == "median-p95":
        passed = (
            stats["median_px"] < args.median_threshold_px
            and stats["p95_px"] < args.p95_threshold_px
        )
    else:
        passed = stats[args.pass_stat + "_px"] < args.threshold_px
    return "PASS" if passed else "FAIL"


def build_insufficient_diagnosis(summary, frames, left, right, args):
    """INSUFFICIENT_DATA 时给出具体原因（机器可读 reason_code + 中文 message），
    让产线报错能区分：图像缺失 / 时间戳配对失败(含 offset 建议) /
    板检测全失败(含失败原因统计) / 覆盖不足 / 模型有效比例不足。"""
    if summary["status"] != "INSUFFICIENT_DATA":
        return None
    stats = summary["statistics"]
    paired = summary["paired_frames"]
    eligible = summary["coverage_eligible_frames"]
    req = summary["required"]

    # 1. RGB 图像缺失
    if not left.frames or not right.frames:
        return dict(
            reason_code="RGB_IMAGES_MISSING",
            message="数据集中未找到 RGB 左右图像（检查 MetaInfo 相机名与数据集完整性）",
        )

    # 2. 时间戳配对失败（0 对）→ 附实测相位差与 offset 建议
    if paired == 0:
        lt = [f[0] for f in left.frames]
        rt = sorted(f[0] for f in right.frames)
        gaps = []
        for t in lt:
            i = bisect.bisect_left(rt, t)
            cands = [(rt[j] - t) / 1e6 for j in (i - 1, i) if 0 <= j < len(rt)]
            gaps.append(min(cands, key=abs))
        gaps = np.array(gaps)
        stable = gaps[len(gaps) // 20:] if len(gaps) > 20 else gaps
        med = float(np.median(stable))
        msg = (
            f"左右RGB时间戳配对失败（0/{len(lt)} 对满足 ≤{args.max_time_gap_ms}ms）："
            f"实测相位差中位 {med:.2f}ms（稳定段范围 {float(stable.min()):.2f}~{float(stable.max()):.2f}ms，"
            f"启动段瞬态已剔除）。"
        )
        if med > args.max_time_gap_ms:
            msg += (
                f"若该机型存在已知时钟基准偏移，请在 config.json 的 rgb_epipolar.per_model "
                f"中配置 right_offset_ms={-med:.3f} 后重测；若配置后极线仍大面积超标，"
                f"则疑似真实触发不同步（可用 scripts/check_rgb_sync.py 确认），需检查设备同步触发。"
            )
        return dict(
            reason_code="TIMESTAMP_PAIRING_FAILED",
            message=msg,
            timestamp_gap_median_ms=med,
            suggested_right_offset_ms=round(-med, 3),
        )

    # 3. 配对成功但板检测全失败 → 附左右失败原因统计
    if eligible == 0:
        from collections import Counter

        reason_cn = {
            "no_marker_seeds": "未找到标记点种子",
            "marker_identity_unresolved": "A/B标记身份无法确认",
            "insufficient_raw_blobs": "圆点数量不足",
            "local_grid_quality_rejected": "局部网格质量不合格",
        }
        lr = Counter(f.get("left_detection_reason") for f in frames if f.get("left_detection_reason"))
        rr = Counter(f.get("right_detection_reason") for f in frames if f.get("right_detection_reason"))

        def top(counter):
            return "、".join(f"{reason_cn.get(k, k)}×{n}" for k, n in counter.most_common(2)) or "无记录"

        return dict(
            reason_code="BOARD_DETECTION_FAILED",
            message=(
                f"已配对 {paired} 帧但标定板检测全部失败（左图主因：{top(lr)}；右图主因：{top(rr)}）。"
                "请检查RGB图像是否正常拍到标定板、曝光与清晰度是否异常。"
            ),
            left_detection_reasons=dict(lr),
            right_detection_reasons=dict(rr),
        )

    # 4. 部分帧成功但覆盖不足
    if eligible < req["min_frames"] or stats["count"] < req["min_points"]:
        return dict(
            reason_code="INSUFFICIENT_COVERAGE",
            message=(
                f"配对 {paired} 帧中仅 {eligible} 帧板检测成功，"
                f"有效帧 {eligible}/{req['min_frames']}、有效点数 {stats['count']}/{req['min_points']} 未达门槛。"
                "请检查采集过程中标定板视野与图像质量后补采。"
            ),
        )

    # 5. 模型有效比例不足（误匹配/遮挡/畸变异常）
    return dict(
        reason_code="LOW_VALID_FRACTION",
        message=(
            f"模型有效点比例 {summary['valid_fraction'] * 100:.1f}% 低于门槛 "
            f"{req['min_valid_fraction'] * 100:.0f}%（误匹配/遮挡/畸变异常）。"
            "请检查标定板是否完整可见、点阵是否污损。"
        ),
    )


def insufficient_data_panel(summary):
    """Render actionable coverage diagnostics even when no point/frame output exists."""
    if summary.get("status") != "INSUFFICIENT_DATA":
        return ""
    diagnosis = summary.get("diagnosis") or {}
    paired = summary.get("paired_frames", 0) or 0
    input_frames = summary.get("input_frames") or {}
    reason_code = diagnosis.get("reason_code")
    message = diagnosis.get("message")
    if not reason_code:
        if paired == 0:
            reason_code = "NO_USABLE_FRAME_PAIRS"
            message = (
                "没有获得可评估的左右 RGB 帧对，未进入标定板检测和极线计算。"
                "可能是 RGB 图像缺失，也可能是时间戳配对失败。"
            )
            if not input_frames:
                message += "该 summary 缺少具体诊断，请用当前版本重新检测以获取输入帧数与实测相位差。"
        else:
            reason_code = "COVERAGE_REQUIREMENTS_NOT_MET"
            message = "有效帧数、有效点数或模型有效比例未达门槛，无法形成可信的极线判定。"
    titles = {
        "RGB_IMAGES_MISSING": "RGB 左右图像缺失",
        "TIMESTAMP_PAIRING_FAILED": "左右 RGB 时间戳配对失败",
        "BOARD_DETECTION_FAILED": "标定板检测全部失败",
        "INSUFFICIENT_COVERAGE": "有效帧或有效点不足",
        "LOW_VALID_FRACTION": "模型有效点比例不足",
        "NO_USABLE_FRAME_PAIRS": "没有可用的左右 RGB 帧对",
        "COVERAGE_REQUIREMENTS_NOT_MET": "数据覆盖未达到门槛",
    }
    actions = {
        "RGB_IMAGES_MISSING": [
            "检查数据集是否完整，以及 MetaInfo.xml 中的左右 RGB 相机名和图像路径是否正确。",
        ],
        "TIMESTAMP_PAIRING_FAILED": [
            "若该机型存在已验证的固定时钟基准偏移，按上方建议值配置 rgb_epipolar.per_model 的 right_offset_ms 后重测；不要按极线误差反复调 offset。",
            "若配置 offset 后运动帧仍大面积超标，用 scripts/check_rgb_sync.py 区分真实异步曝光与点匹配问题。",
        ],
        "BOARD_DETECTION_FAILED": [
            "检查左右 RGB 图像是否正常拍到标定板，并排查曝光、清晰度、遮挡和运动模糊。",
        ],
        "INSUFFICIENT_COVERAGE": [
            "补采标定板清晰可见的数据，使有效帧数和有效点数达到门槛。",
        ],
        "LOW_VALID_FRACTION": [
            "检查标定板是否完整可见、点阵是否污损，以及左右点号是否发生误匹配。",
        ],
        "NO_USABLE_FRAME_PAIRS": [
            "先检查左右 RGB 图像是否齐全；图像齐全时，再检查时间配对阈值与机型级 left/right_offset_ms 配置。",
        ],
        "COVERAGE_REQUIREMENTS_NOT_MET": [
            "查看下方实测值与门槛，针对有效帧、有效点或模型有效比例补采和排查。",
        ],
    }
    required = summary.get("required") or {}
    stats = summary.get("statistics") or {}
    pairing = summary.get("time_pairing") or {}
    rows = []
    if input_frames:
        rows.append(("输入图像帧（左 / 右）", f"{input_frames.get('left', '—')} / {input_frames.get('right', '—')}"))
    rows.extend([
        ("满足同步条件的配对帧", summary.get("paired_frames", "—")),
        ("实际尝试检测帧", summary.get("evaluated_frames", "—")),
        ("有效帧（实测 / 门槛）", f"{summary.get('coverage_eligible_frames', '—')} / {required.get('min_frames', '—')}"),
        ("有效点（实测 / 门槛）", f"{stats.get('count', '—')} / {required.get('min_points', '—')}"),
        ("原始匹配点", summary.get("raw_matches", "—")),
    ])
    valid_fraction = summary.get("valid_fraction")
    if valid_fraction is not None:
        required_fraction = required.get("min_valid_fraction")
        threshold_text = f"{required_fraction * 100:.0f}%" if required_fraction is not None else "—"
        rows.append(("模型有效比例（实测 / 门槛）", f"{valid_fraction * 100:.1f}% / {threshold_text}"))
    if pairing:
        rows.extend([
            ("时间配对阈值", f"≤ {pairing.get('max_gap_ms', '—')} ms"),
            ("已配置偏移（left / right）", f"{pairing.get('left_offset_ms', '—')} / {pairing.get('right_offset_ms', '—')} ms"),
        ])
    for key, label, suffix in [
        ("timestamp_gap_median_ms", "实测相位差中位（R-L）", " ms"),
        ("suggested_right_offset_ms", "建议 right_offset_ms", " ms"),
    ]:
        value = diagnosis.get(key)
        if value is not None:
            rows.append((label, f"{value:.3f}{suffix}"))
    for side, label in [("left_detection_reasons", "左图板检测失败原因"), ("right_detection_reasons", "右图板检测失败原因")]:
        reasons = diagnosis.get(side)
        if reasons:
            rows.append((label, "；".join(f"{name} × {count}" for name, count in reasons.items())))
    table = "".join(
        f"<tr><th>{html.escape(str(label))}</th><td>{html.escape(str(value))}</td></tr>"
        for label, value in rows
    )
    action_html = "".join(f"<li>{html.escape(action)}</li>" for action in actions.get(reason_code, []))
    return (
        "<section id='diagnosis' class='diagnosis'>"
        f"<h2>失败原因：{html.escape(titles.get(reason_code, '数据覆盖不足'))}</h2>"
        f"<p><code>{html.escape(reason_code)}</code></p>"
        f"<p class='diagnosis-message'>{html.escape(message or '未提供具体诊断。')}</p>"
        "<p><strong>为什么 median / p95 显示“—”：</strong>没有有效点时不计算误差统计；这不表示误差为 0，也不表示检测通过。</p>"
        f"<h3>本次实际数据</h3><table class='diagnosis-table'>{table}</table>"
        f"<h3>处理建议</h3><ol>{action_html}</ol>"
        "</section>"
    )


def acceptance_threshold_panel(summary):
    """Show the effective acceptance thresholds beside the measured values."""
    stats = summary.get("statistics") or {}
    required = summary.get("required") or {}
    pairing = summary.get("time_pairing") or {}
    diagnosis = summary.get("diagnosis") or {}
    rows = []

    def fmt(value, digits=3, suffix=""):
        if value is None:
            return None
        return f"{value:.{digits}f}{suffix}" if isinstance(value, float) else f"{value}{suffix}"

    def add(label, threshold, measured, passed=None, informational=False):
        if informational:
            verdict = "—"
        elif measured is None:
            verdict = "<span class='fail'>无数据</span>"
        elif passed is None:
            verdict = "—"
        else:
            verdict = "<span class='pass'>符合</span>" if passed else "<span class='fail'>不符合</span>"
        rows.append(
            f"<tr><th>{html.escape(label)}</th><td>{html.escape(str(threshold))}</td>"
            f"<td>{html.escape(str(measured if measured is not None else '—'))}</td><td>{verdict}</td></tr>"
        )

    if summary.get("pass_stat") == "median-p95":
        for label, stat_key, threshold_key in [
            ("极线误差 median", "median_px", "median_threshold_px"),
            ("极线误差 p95", "p95_px", "p95_threshold_px"),
        ]:
            threshold = summary.get(threshold_key)
            measured = stats.get(stat_key)
            add(
                label,
                f"< {threshold} px（严格小于）",
                fmt(measured, suffix=" px"),
                None if measured is None or threshold is None else measured < threshold,
            )
    else:
        stat = summary.get("pass_stat")
        threshold = summary.get("threshold_px")
        measured = stats.get(f"{stat}_px")
        add(
            f"极线误差 {stat}",
            f"< {threshold} px（严格小于）",
            fmt(measured, suffix=" px"),
            None if measured is None or threshold is None else measured < threshold,
        )

    eligible_frames = summary.get("coverage_eligible_frames")
    min_frames = required.get("min_frames")
    add(
        "有效帧数",
        f"≥ {min_frames}",
        eligible_frames,
        None if eligible_frames is None or min_frames is None else eligible_frames >= min_frames,
    )
    valid_points = stats.get("count")
    min_points = required.get("min_points")
    add(
        "总有效点数",
        f"≥ {min_points}",
        valid_points,
        None if valid_points is None or min_points is None else valid_points >= min_points,
    )
    valid_fraction = summary.get("valid_fraction")
    min_valid_fraction = required.get("min_valid_fraction")
    add(
        "模型有效点比例",
        f"≥ {min_valid_fraction * 100:.0f}%" if min_valid_fraction is not None else "—",
        fmt(valid_fraction * 100, digits=1, suffix="%") if valid_fraction is not None else None,
        None if valid_fraction is None or min_valid_fraction is None else valid_fraction >= min_valid_fraction,
    )
    add("单帧最少有效点", f"≥ {required.get('min_frame_matches', '—')}", "逐帧应用", informational=True)
    if pairing:
        add(
            "左右 RGB 时间戳配对差",
            f"≤ {pairing.get('max_gap_ms', '—')} ms",
            fmt(diagnosis.get("timestamp_gap_median_ms"), suffix=" ms"),
            informational=True,
        )
    return (
        "<section id='thresholds' class='thresholds'><h2>本次实际生效的判定阈值</h2>"
        "<p>阈值来自本次任务配置与脚本参数；实测值为空表示没有可计算的数据。</p>"
        "<table><tr><th>判定项目</th><th>实际生效阈值</th><th>实测值</th><th>单项结果</th></tr>"
        + "".join(rows)
        + "</table></section>"
    )


def write_outputs(output, summary, frames, points, visualizations=None):
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    for filename, records in [("frames.csv", frames), ("points.csv", points)]:
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            if records:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    escape = lambda value: html.escape(str(value))
    diagnosis_html = insufficient_data_panel(summary)
    threshold_html = acceptance_threshold_panel(summary)
    text = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>RGB epipolar evaluation</title><style>body{font:15px/1.7 system-ui;max-width:1200px;margin:32px auto;padding:16px}pre{white-space:pre-wrap}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}.diagnosis{border:2px solid #c62828;border-radius:8px;background:#fff5f5;padding:16px 20px;margin:18px 0}.diagnosis h2{color:#b71c1c;margin-top:0}.diagnosis-message{font-size:17px;font-weight:600;white-space:pre-wrap}.diagnosis code{background:#ffe0e0;padding:2px 6px}.diagnosis-table{width:100%;max-width:850px;background:#fff}.diagnosis-table th{text-align:left;width:270px;background:#ffecec}.thresholds{border:1px solid #7b9bb8;border-radius:8px;background:#f6f9fc;padding:16px 20px;margin:18px 0}.thresholds h2{margin-top:0;color:#24577d}.thresholds table{width:100%;background:#fff}.thresholds th{text-align:left}.pass{color:#177245;font-weight:700}.fail{color:#c62828;font-weight:700}</style>'
    if summary["pass_stat"] == "median-p95":
        rule = (
            f"median &lt;{summary['median_threshold_px']} px 且 "
            f"p95 &lt;{summary['p95_threshold_px']} px；max 只记录、不管控"
        )
    else:
        rule = f"{escape(summary['pass_stat'])} &lt;{summary['threshold_px']} px"
    text += f'<h1>RGB 极线误差：{escape(summary["status"])}</h1>'
    text += diagnosis_html
    text += threshold_html
    text += f'<p>原始图像像素下的一阶对称点到极线曲线距离。通过条件：{rule}。另需满足数据覆盖要求。匹配不使用待评价标定进行极线筛选。</p>'
    text += (
        "<p>逐点 below_threshold 及占比仅是相对参考阈值的诊断统计，不额外限制 max。</p>"
    )
    text += "<p>本批相机已确认为全局快门。重复点阵误匹配、曝光不同步及运动模糊也可能增大误差；FAIL 不能单独归因为标定错误。极线误差不能认证基线绝对尺度。</p>"
    text += (
        "<p>"
        + ('<a href="#diagnosis">失败原因与处理建议</a> · ' if diagnosis_html else "")
        + '<a href="#thresholds">实际阈值与实测值</a> · <a href="#effects">检测与极线图片</a> · <a href="#cdf">误差分布</a> · <a href="#frames">逐帧统计</a> · <a href="points.csv">逐点 CSV</a> · <a href="summary.json">完整 JSON</a></p><details><summary>完整参数与来源</summary><pre>'
        + escape(json.dumps(summary, ensure_ascii=False, indent=2))
        + "</pre></details>"
    )
    metric_values = summary.get("statistics", {})

    def display(value):
        return (
            "—"
            if value is None
            else f"{value:.4f}" if isinstance(value, float) else str(value)
        )

    text += (
        "<h2>检测结果</h2><table><tr>"
        + "".join(
            f"<th>{name}</th>"
            for name in [
                "有效点",
                "median px",
                "p95 px",
                "max px（记录）",
                "尝试帧",
                "有效帧",
            ]
        )
        + "</tr><tr>"
        + "".join(
            f"<td>{display(v)}</td>"
            for v in [
                metric_values.get("count"),
                metric_values.get("median_px"),
                metric_values.get("p95_px"),
                metric_values.get("max_px"),
                summary.get("evaluated_frames"),
                summary.get("coverage_eligible_frames"),
            ]
        )
        + "</tr></table>"
    )
    if "scan_policy" in summary:
        text += "<h2>扫描与数据覆盖诊断</h2><p>先均匀扫描首批，未达到有效帧目标时继续补帧；不依据极线误差决定是否补帧或停止。所有已测有效点均计入统计。</p>"
        text += "<pre>" + escape(json.dumps(summary["scan_policy"], ensure_ascii=False, indent=2)) + "</pre>"
    text += '<details id="frames"><summary>展开逐帧结果</summary><table><tr><th>左时间 ns</th><th>右时间 ns</th><th>时间差 ms</th><th>左板数</th><th>右板数</th><th>有效点</th><th>不足原因</th><th>左检测原因</th><th>右检测原因</th><th>median px</th><th>p95 px</th><th>max px</th></tr>'
    for frame in frames:
        text += (
            "<tr>"
            + "".join(
                f"<td>{escape(frame.get(k, '—'))}</td>"
                for k in [
                    "left_timestamp_ns",
                    "right_timestamp_ns",
                    "gap_ms",
                    "detected_left_boards",
                    "detected_right_boards",
                    "count",
                    "failure_reason",
                    "left_detection_reason",
                    "right_detection_reason",
                    "median_px",
                    "p95_px",
                    "max_px",
                ]
            )
            + "</tr>"
        )
    text += "</table></details>" + error_charts(points, frames, summary)
    text += "<h2 id=\"effects\">标定板检测与极线效果</h2><p>首批按时间均匀选取展示帧，包含未检出情况。圆点和点号来自标定板；极线曲线只用于展示，不用于筛选对应点。</p>"
    if not visualizations:
        text += "<p><strong>本次没有可展示的检测图：</strong>未获得可评估的配对帧，或展示帧未产生有效匹配。请先按上方失败原因处理；不能据此认定标定合格。</p>"
    for view in visualizations or []:
        text += f'<h3>左 {view["left_timestamp_ns"]} ns / 右 {view["right_timestamp_ns"]} ns</h3>'
        text += f'<p>检测点与板身份</p><img style="max-width:100%" src="data:image/jpeg;base64,{view["detection_b64"]}">'
        text += f'<p>同名点连线与右图极线曲线；较大误差以红点提示，仅为诊断，不增加 max 管控。</p><img style="max-width:100%" src="data:image/jpeg;base64,{view["epipolar_b64"]}">'
    text += (
        '<p><a href="board_detection.json">标定板身份、格点对应与检测审计</a></p>'
        if (output / "board_detection.json").exists()
        else ""
    )
    (output / "report.html").write_text(text + "</html>", encoding="utf-8")


def load_board_config(args):
    path = args.target_config
    if path is None:
        path = next(
            (
                p / "Target-config.xml"
                for p in [
                    args.dataset,
                    args.dataset / "qvrdataset",
                    args.dataset.parent,
                ]
                if (p / "Target-config.xml").is_file()
            ),
            None,
        )
    config = dict(rows=48, cols=24, apex=[23, 13], source="XRCalib default A/B layout")
    if path is not None:
        patterns = ET.fromstring(
            re.sub(r"<!--.*?-->", "", path.read_text(), flags=re.S)
        ).findall(".//DotPattern")
        if not patterns:
            raise ValueError(f"No DotPattern in {path}")
        layouts = {
            (
                int(p.get("dotsX")),
                int(p.get("dotsY")),
                int(p.get("apexDotIndexX")),
                int(p.get("apexDotIndexY")),
            )
            for p in patterns
        }
        if len(layouts) != 1:
            raise ValueError(
                "Multiple distinct board layouts in target config are not supported"
            )
        rows, cols, i, j = next(iter(layouts))
        config.update(
            rows=rows,
            cols=cols,
            apex=[i, j],
            source=str(path.resolve()),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    for name, key in [("board_rows", "rows"), ("board_cols", "cols")]:
        value = getattr(args, name)
        if value is not None:
            config[key] = value
    if args.board_apex_i is not None:
        config["apex"][0] = args.board_apex_i
    if args.board_apex_j is not None:
        config["apex"][1] = args.board_apex_j
    if min(config["rows"], config["cols"]) < 4 or not (
        1 <= config["apex"][0] < config["rows"] - 1
        and 2 <= config["apex"][1] < config["cols"]
    ):
        raise ValueError(
            "Board dimensions/apex do not support the three-marker pattern"
        )
    config.update(board_type=args.board_type, image_only_correspondences=True)
    return config


def render_board_effects(
    output,
    index,
    left_ts,
    right_ts,
    left,
    right,
    pl,
    pr,
    errors,
    ids,
    view_data,
    left_camera,
    right_camera,
    rotation,
    translation,
    width,
):
    """Native image overlays; stereo curves are visualization only."""
    l = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    r = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
    palette = [
        (40, 210, 50),
        (255, 160, 20),
        (30, 210, 240),
        (220, 80, 220),
        (220, 180, 30),
    ]
    for image, side in [(l, "left"), (r, "right")]:
        for board in view_data.get(side, []):
            color = (40, 210, 50) if board["identity"] == "A" else (255, 180, 30)
            for pixel in board["pixels"]:
                cv2.circle(
                    image, tuple(np.rint(pixel).astype(int)), 3, color, 1, cv2.LINE_AA
                )
            anchor = tuple(np.rint(board["apex_px"]).astype(int))
            cv2.circle(image, anchor, 14, (0, 230, 255), 2)
            cv2.putText(
                image,
                board["identity"],
                (anchor[0] + 15, anchor[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 220, 255),
                2,
            )
    for image, side in [(l, "left"), (r, "right")]:
        for rejected in view_data.get("rejected", []):
            p = tuple(np.rint(rejected[side + "_pixel"]).astype(int))
            cv2.drawMarker(image, p, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
    if not view_data:
        for image, pixels in [(l, pl), (r, pr)]:
            for p in pixels:
                cv2.circle(image, tuple(np.rint(p).astype(int)), 4, (40, 210, 50), 1)

    def canvas(a, b):
        h = max(
            1,
            int(min(600, width / (a.shape[1] / a.shape[0] + b.shape[1] / b.shape[0]))),
        )
        return np.hstack(
            [
                cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h)),
                cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h)),
            ]
        )

    detection = canvas(l, r)
    a = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    b = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
    chosen = np.linspace(0, len(pl) - 1, min(12, len(pl)), dtype=int) if len(pl) else []
    for number, j in enumerate(chosen):
        color = palette[number % len(palette)]
        ray = consistent_unproject(left_camera, pl[j])
        if ray is not None:
            depth = np.geomspace(0.03, 1000.0, 160)
            xyz = (ray[None, :] * depth[:, None]) @ rotation.T + translation
            projected = right_camera.project_local_to_pixel(xyz)
            valid = (
                np.isfinite(projected).all(1)
                & (projected[:, 0] >= 0)
                & (projected[:, 0] < right.shape[1])
                & (projected[:, 1] >= 0)
                & (projected[:, 1] < right.shape[0])
            )
            for k in range(len(projected) - 1):
                if valid[k] and valid[k + 1]:
                    cv2.line(
                        b,
                        tuple(np.rint(projected[k]).astype(int)),
                        tuple(np.rint(projected[k + 1]).astype(int)),
                        color,
                        1,
                        cv2.LINE_AA,
                    )
        identity, grid_i, grid_j = ids[j]
        label = f"{identity}:{grid_i},{grid_j}" if identity else f"{number}"
        for image, point in [(a, pl[j]), (b, pr[j])]:
            p = tuple(np.rint(point).astype(int))
            cv2.circle(image, p, 7, color, 2)
            cv2.putText(
                image,
                label,
                (p[0] + 8, p[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
            )
    stereo = canvas(a, b)
    # Lines connect corresponding grid IDs; no appearance matching is performed.
    if len(pl):
        h = stereo.shape[0]
        lw = int(left.shape[1] * h / left.shape[0])
        ls = h / left.shape[0]
        rs = h / right.shape[0]
        for number, j in enumerate(chosen):
            start = tuple(np.rint(pl[j] * ls).astype(int))
            end = tuple(np.rint(pr[j] * rs + [lw, 0]).astype(int))
            overlay = stereo.copy()
            cv2.line(
                overlay, start, end, palette[number % len(palette)], 1, cv2.LINE_AA
            )
            stereo = cv2.addWeighted(overlay, 0.35, stereo, 0.65, 0)
    if not len(pl):
        cv2.putText(
            stereo,
            "NO UNAMBIGUOUS COMMON BOARD POINTS",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
    directory = output / "visualizations"
    directory.mkdir(parents=True, exist_ok=True)
    images = {}
    for name, image in [("detection", detection), ("epipolar", stereo)]:
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise ValueError("Cannot encode board visualization")
        path = directory / f"frame_{index:04d}_{name}.jpg"
        path.write_bytes(encoded.tobytes())
        images[name + "_file"] = str(path.relative_to(output))
        images[name + "_b64"] = base64.b64encode(encoded).decode()
    return dict(left_timestamp_ns=left_ts, right_timestamp_ns=right_ts, **images)


def error_charts(points, frames, summary):
    values = np.array(
        [p["epipolar_px"] for p in points if p.get("epipolar_px") is not None], float
    )
    if not len(values):
        return "<h2>误差分布</h2><p>无有效误差点。</p>"
    sorted_values = np.sort(values)
    indices = np.linspace(0, len(values) - 1, min(300, len(values)), dtype=int)
    # Display up to the largest value; CDF avoids losing the bulk to a few tails.
    low = max(min(float(values.min()), 0.01), 1e-5)
    high = max(float(values.max()), 2.0)

    def x(value):
        return 65 + 690 * (np.log10(max(value, low)) - np.log10(low)) / (
            np.log10(high) - np.log10(low)
        )

    curve = " ".join(
        f"{x(sorted_values[i]):.2f},{315-260*(i+1)/len(values):.2f}" for i in indices
    )
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 370" role="img" aria-label="极线误差累计分布"><rect width="820" height="370" fill="white"/><path d="M65 40 V315 H755" stroke="#456" fill="none"/>'
    svg += f'<polyline points="{curve}" fill="none" stroke="#1675ad" stroke-width="2"/>'
    for percentage in [0, 50, 95, 100]:
        y = 315 - 260 * percentage / 100
        svg += f'<text x="15" y="{y+4}" font-size="12">{percentage}%</text>'
    for value in [0.01, 0.1, 1.0, 1.5, 10.0, 100.0, 1000.0]:
        if low <= value <= high:
            xx = x(value)
            svg += f'<path d="M{xx} 315 V322" stroke="#456"/><text x="{xx}" y="340" font-size="12" text-anchor="middle">{value:g}</text>'
    limits = summary.get("acceptance_thresholds_px", {})
    for limit_index, (name, value) in enumerate(limits.items()):
        if low <= value <= high:
            xx = x(value)
            svg += f'<path d="M{xx} 50 V315" stroke="#bd5b28" stroke-dasharray="5 4"/><text x="{xx+4}" y="{35+18*limit_index}" font-size="12">{html.escape(name)} {value:g}px</text>'
    svg += '<text x="410" y="365" font-size="13" text-anchor="middle">原始图像极线误差 px（横轴对数；0 值显示于左边界）</text></svg>'
    return (
        '<h2 id="cdf">误差累计分布</h2><div style="max-width:900px">' + svg + "</div>"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="QVR capture, qvrdataset, or a single dataset root",
    )
    parser.add_argument(
        "--calibration",
        required=True,
        type=Path,
        help="Existing xrcalib device_calibration.xml",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--annotate-calibration-xml", action="store_true",
                        help="Write a result comment to calibration XML only on PASS; preserve original in .rgb_epipolar.bak")
    parser.add_argument(
        "--sdk-path", type=Path, default=ROOT / "sdk/pycameramodel"
    )
    parser.add_argument(
        "--matches-csv",
        type=Path,
        help="Optional trusted board correspondences; otherwise detect marked dot boards from images",
    )
    parser.add_argument("--left-camera")
    parser.add_argument("--right-camera")
    parser.add_argument(
        "--threshold-px",
        type=float,
        default=None,
        help="Single-stat modes only; default 1.0 px",
    )
    parser.add_argument(
        "--median-threshold-px",
        type=float,
        default=1.0,
        help="Combined production rule: median must be strictly below this",
    )
    parser.add_argument(
        "--p95-threshold-px",
        type=float,
        default=1.5,
        help="Combined production rule: p95 must be strictly below this",
    )
    parser.add_argument(
        "--pass-stat",
        choices=["median-p95", "max", "p95", "median"],
        default="median-p95",
        help="Default production rule: median and p95 limits together; max is not controlled",
    )
    parser.add_argument("--max-time-gap-ms", type=float, default=1.0)
    parser.add_argument("--left-offset-ms", type=float, default=0.0)
    parser.add_argument("--right-offset-ms", type=float, default=0.0)
    parser.add_argument("--max-frames", type=int, default=20,
                        help="Initial time-stratified batch size; unsuccessful coverage triggers supplementation")
    parser.add_argument("--max-scan-frames", type=int, default=0,
                        help="Total attempted-frame cap; 0 scans all available pairs if needed")
    parser.add_argument("--target-valid-frames", type=int, default=10,
                        help="Coverage target for supplementation, independent of epipolar error")
    parser.add_argument(
        "--target-config",
        type=Path,
        help="XRCalib Target-config.xml; auto-discovered beside capture",
    )
    parser.add_argument("--board-rows", type=int)
    parser.add_argument("--board-cols", type=int)
    parser.add_argument("--board-apex-i", type=int)
    parser.add_argument("--board-apex-j", type=int)
    parser.add_argument("--board-type", choices=["any", "A", "B"], default="any")
    parser.add_argument("--min-board-points", type=int, default=25)
    parser.add_argument("--max-board-points", type=int, default=400)
    parser.add_argument("--board-max-axis-angle-deg", type=float, default=30.0)
    parser.add_argument("--visualization-frames", type=int, default=3)
    parser.add_argument("--visualization-width", type=int, default=1600)
    parser.add_argument("--min-frame-matches", type=int, default=20)
    parser.add_argument("--min-frames", type=int, default=3)
    parser.add_argument("--min-points", type=int, default=100)
    parser.add_argument("--min-valid-fraction", type=float, default=0.95)
    args = parser.parse_args(argv)
    if args.pass_stat == "median-p95" and args.threshold_px is not None:
        parser.error(
            "--threshold-px applies to single-stat modes; use --median-threshold-px and --p95-threshold-px with median-p95"
        )
    if args.threshold_px is None:
        args.threshold_px = (
            args.median_threshold_px if args.pass_stat == "median-p95" else 1.0
        )
    if (
        not np.isfinite(
            [
                args.threshold_px,
                args.median_threshold_px,
                args.p95_threshold_px,
                args.max_time_gap_ms,
                args.left_offset_ms,
                args.right_offset_ms,
                args.board_max_axis_angle_deg,
                args.min_valid_fraction,
            ]
        ).all()
        or args.threshold_px <= 0
        or args.median_threshold_px <= 0
        or args.p95_threshold_px <= 0
        or args.max_time_gap_ms < 0
        or args.max_frames < 1
        or args.max_scan_frames < 0
        or args.target_valid_frames < 1
        or args.min_board_points < 12
        or args.max_board_points < 1
        or not 0 < args.board_max_axis_angle_deg < 90
        or args.visualization_frames < 0
        or args.visualization_width < 400
        or not 0 < args.min_valid_fraction <= 1
        or min(args.min_frames, args.min_points, args.min_frame_matches) < 1
    ):
        parser.error("Invalid threshold, matching, coverage or frame-limit option")
    cv2.setNumThreads(2)
    cv2.setRNGSeed(20261113)
    sys.path.insert(0, str(args.sdk_path.resolve()))
    from pycameramodel.device import Device

    calibration_uid = ET.parse(args.calibration).getroot().get("deviceUID")
    dataset_uid = None
    for directory in [args.dataset, args.dataset / "qvrdataset", args.dataset.parent]:
        reference = directory / "device_calibration.xml"
        if reference.is_file():
            dataset_uid = ET.parse(reference).getroot().get("deviceUID")
            if dataset_uid:
                break
    if dataset_uid and calibration_uid and dataset_uid != calibration_uid:
        raise ValueError(
            f"Device UID mismatch: dataset={dataset_uid}, calibration={calibration_uid}"
        )
    input_calibration_sha256 = hashlib.sha256(args.calibration.read_bytes()).hexdigest()
    device = Device(str(args.calibration))
    captures = discover_streams(args.dataset)
    capture, left, right = choose_cameras(
        device.cameras, captures, args.left_camera, args.right_camera
    )
    lc, rc = device.cameras[left.name], device.cameras[right.name]
    rotation, translation, essential = relative_geometry(lc, rc)
    pairs = pair_frames(
        left.frames,
        right.frames,
        round(args.max_time_gap_ms * 1e6),
        round(args.left_offset_ms * 1e6),
        round(args.right_offset_ms * 1e6),
    )
    correspondences = (
        load_correspondences(args.matches_csv) if args.matches_csv else None
    )
    if correspondences is not None:
        pairs = [pair for pair in pairs if (pair[0][0], pair[1][0]) in correspondences]
        if not pairs:
            raise ValueError(
                "No CSV timestamp pairs match the discovered images and synchronization tolerance"
            )
    all_pairs = len(pairs)
    order = scan_order(len(pairs), args.max_frames)
    if args.max_scan_frames:
        order = order[:args.max_scan_frames]
    pairs = [pairs[i] for i in order]
    initial_batch = min(args.max_frames, len(pairs))
    coverage_target = max(args.min_frames, args.target_valid_frames)
    board_config = load_board_config(args)
    visual_indices = (
        set(
            np.linspace(
                0, initial_batch - 1, min(args.visualization_frames, initial_batch), dtype=int
            )
        )
        if pairs
        else set()
    )
    frames, points, errors, board_audits, visualizations = [], [], [], [], []
    timings = dict(
        image_read=0.0, board_detection=0.0, epipolar_metric=0.0, visualization=0.0
    )
    raw_count = 0
    for index, (lf, rf, gap) in enumerate(pairs):
        started = time.perf_counter()
        li = read_image(left, lf, lc.camera_model.size)
        ri = read_image(right, rf, rc.camera_model.size)
        timings["image_read"] += time.perf_counter() - started
        started = time.perf_counter()
        if correspondences is not None:
            measured = correspondences[(lf[0], rf[0])]
            pl, pr = measured[:, :2], measured[:, 2:]
            for pixels, image in [(pl, li), (pr, ri)]:
                if not (
                    (pixels >= 0).all()
                    and (pixels[:, 0] < image.shape[1]).all()
                    and (pixels[:, 1] < image.shape[0]).all()
                ):
                    raise ValueError("CSV point outside original camera image")
            point_ids = [("", None, None)] * len(pl)
            board_audit = dict(
                method="supplied_board_correspondences", matched_points=len(pl)
            )
            view_data = {}
        else:
            detector_directory = str(Path(__file__).resolve().parent)
            if detector_directory not in sys.path:
                sys.path.insert(0, detector_directory)
            from rgb_board_detector import match_board_points

            pl, pr, point_ids, board_audit = match_board_points(
                li,
                ri,
                rows=board_config["rows"],
                cols=board_config["cols"],
                apex=tuple(board_config["apex"]),
                min_points=args.min_board_points,
                max_points=args.max_board_points,
                board_type=args.board_type,
                max_axis_angle_deg=args.board_max_axis_angle_deg,
            )
            view_data = board_audit.pop("_visualization", {})
        timings["board_detection"] += time.perf_counter() - started
        if len(pl) < args.min_frame_matches:
            if board_audit.get("method") == "supplied_board_correspondences":
                failure_reason = "insufficient_supplied_points"
            elif not board_audit["left"]["boards"] or not board_audit["right"]["boards"]:
                failure_reason = "board_detection_failed"
            elif not board_audit.get("matched_boards"):
                failure_reason = "board_identity_or_axis_mismatch"
            else:
                failure_reason = "local_grid_quality_rejected"
        else:
            failure_reason = ""
        board_audits.append(
            dict(left_timestamp_ns=lf[0], right_timestamp_ns=rf[0], **board_audit)
        )
        started = time.perf_counter()
        error = epipolar_errors(lc, rc, pl, pr, essential)
        timings["epipolar_metric"] += time.perf_counter() - started
        stats = summarize(error, args.threshold_px)
        eligible = stats["count"] >= args.min_frame_matches
        errors.extend(error.tolist())
        raw_count += len(error)
        frames.append(
            dict(
                left_timestamp_ns=lf[0],
                right_timestamp_ns=rf[0],
                left_image=str(lf[1]),
                right_image=str(rf[1]),
                gap_ms=gap / 1e6,
                correspondence_method=board_audit["method"],
                detected_left_boards=len(board_audit.get("left", {}).get("boards", [])),
                detected_right_boards=len(
                    board_audit.get("right", {}).get("boards", [])
                ),
                verified_matches=len(error),
                raw_matches=len(error),
                invalid_points=int(np.count_nonzero(~np.isfinite(error))),
                coverage_eligible=eligible,
                failure_reason=((failure_reason or "camera_model_invalid_points") if not eligible else ""),
                left_detection_reason=board_audit.get("left", {}).get("failure_reason"),
                right_detection_reason=board_audit.get("right", {}).get("failure_reason"),
                left_exposure_ns=lf[2],
                right_exposure_ns=rf[2],
                left_rolling_shutter_ns=lf[3],
                right_rolling_shutter_ns=rf[3],
                **stats,
            )
        )
        for a, b, e, point_id in zip(pl, pr, error, point_ids):
            points.append(
                dict(
                    left_timestamp_ns=lf[0],
                    right_timestamp_ns=rf[0],
                    u_left=float(a[0]),
                    v_left=float(a[1]),
                    u_right=float(b[0]),
                    v_right=float(b[1]),
                    board_id=point_id[0],
                    grid_i=point_id[1],
                    grid_j=point_id[2],
                    epipolar_px=float(e) if np.isfinite(e) else None,
                    below_threshold=(
                        bool(e < args.threshold_px) if np.isfinite(e) else None
                    ),
                    used_in_summary=bool(np.isfinite(e)),
                )
            )
        if index in visual_indices:
            started = time.perf_counter()
            visualizations.append(
                render_board_effects(
                    args.output,
                    index,
                    lf[0],
                    rf[0],
                    li,
                    ri,
                    pl,
                    pr,
                    error,
                    point_ids,
                    view_data,
                    lc,
                    rc,
                    rotation,
                    translation,
                    args.visualization_width,
                )
            )
            timings["visualization"] += time.perf_counter() - started
        print(
            f"[{index+1}/{len(pairs)}] gap={gap/1e6:.4f} ms, matches={len(error)}, "
            f'valid={stats["count"]}, p95={stats["p95_px"]}',
            flush=True,
        )
        # Only coverage controls supplementation. Never stop on median/p95 or PASS.
        if ((index + 1) >= initial_batch
                and ((index + 1) % args.max_frames == 0 or index + 1 == len(pairs))
                and sum(f["coverage_eligible"] for f in frames) >= coverage_target
                and sum(f["count"] for f in frames) >= args.min_points
                and sum(f["count"] for f in frames) / max(raw_count, 1) >= args.min_valid_fraction):
            break
    stats = summarize(errors, args.threshold_px)
    eligible_frames = sum(f["coverage_eligible"] for f in frames)
    summary = dict(
        status=verdict(stats, eligible_frames, raw_count, args),
        calibration_sha256=input_calibration_sha256,
        shutter_model="global",
        shutter_model_source="user confirmed current devices",
        calibration_device_uid=calibration_uid,
        dataset_device_uid=dataset_uid,
        calibration=str(args.calibration.resolve()),
        dataset=str(args.dataset.resolve()),
        capture=str(capture.resolve()),
        cameras=dict(
            left=left.name,
            right=right.name,
            left_metadata=str(left.meta),
            right_metadata=str(right.meta),
            left_roi=list(left.roi),
            right_roi=list(right.roi),
            left_size=list(lc.camera_model.size),
            right_size=list(rc.camera_model.size),
        ),
        metric="first_order_symmetric_point_to_distorted_epipolar_curve_rms_native_px",
        inverse_reprojection_tolerance_px=0.001,
        inverse_validation="SDK ray + fixed-model numeric refinement; finite forward-domain roundtrip required",
        threshold_px=args.threshold_px if args.pass_stat != "median-p95" else None,
        point_reference_threshold_px=args.threshold_px,
        median_threshold_px=(
            args.median_threshold_px if args.pass_stat == "median-p95" else None
        ),
        p95_threshold_px=(
            args.p95_threshold_px if args.pass_stat == "median-p95" else None
        ),
        max_controlled=args.pass_stat == "max",
        acceptance_thresholds_px=(
            {"median": args.median_threshold_px, "p95": args.p95_threshold_px}
            if args.pass_stat == "median-p95"
            else {args.pass_stat: args.threshold_px}
        ),
        comparison="strictly_less_than",
        pass_stat=args.pass_stat,
        statistics=stats,
        input_frames=dict(left=len(left.frames), right=len(right.frames)),
        paired_frames=all_pairs,
        evaluated_frames=len(frames),
        scan_policy=dict(initial_batch_frames=args.max_frames,
                         max_scan_frames=args.max_scan_frames,
                         target_valid_frames=coverage_target,
                         stop_depends_on_epipolar_error=False,
                         supplemental_frames=max(0, len(frames)-initial_batch),
                         remaining_unattempted_pairs=all_pairs-len(frames)),
        coverage_eligible_frames=eligible_frames,
        raw_matches=raw_count,
        valid_fraction=stats["count"] / max(raw_count, 1),
        required=dict(
            min_frames=args.min_frames,
            min_points=args.min_points,
            min_frame_matches=args.min_frame_matches,
            min_valid_fraction=args.min_valid_fraction,
        ),
        time_pairing=dict(
            max_gap_ms=args.max_time_gap_ms,
            left_offset_ms=args.left_offset_ms,
            right_offset_ms=args.right_offset_ms,
            xml_time_alignment_applied=False,
        ),
        geometry=dict(
            R_right_left=rotation.tolist(),
            t_right_left_m=translation.tolist(),
            baseline_m=float(np.linalg.norm(translation)),
        ),
        matching=dict(
            method=(
                "supplied physical-point correspondences"
                if correspondences is not None
                else "marked_dot_board"
            ),
            correspondences_csv=str(args.matches_csv) if args.matches_csv else None,
            correspondences_sha256=(
                hashlib.sha256(args.matches_csv.read_bytes()).hexdigest()
                if args.matches_csv
                else None
            ),
            calibration_based_filtering=False,
            uses_sift=False,
            detector_reference="E6/dataset_analysis/camera_analysis_board.py (image-grid extraction adapted)",
            detector_module_sha256=(
                hashlib.sha256(
                    (Path(__file__).parent / "rgb_board_detector.py").read_bytes()
                ).hexdigest()
                if correspondences is None
                else None
            ),
            board_config=board_config,
            min_board_points=args.min_board_points,
            max_board_points=args.max_board_points,
            max_image_axis_angle_deg=args.board_max_axis_angle_deg,
        ),
        timings_s=timings,
        visualization_files=[
            {k: v for k, v in item.items() if not k.endswith("_b64")}
            for item in visualizations
        ],
        limitations=[
            "First-order native-pixel curve distance, not rectified-image pixels.",
            "Current devices are confirmed global shutter; metadata rollingShutterSkewNs is not evidence of rolling shutter. Appearance errors, repeated dots, timing and motion blur can increase residuals.",
            "Marked-board identity and unambiguous image lattice directions are required; unresolved boards provide no matches.",
            "No baseline-scale or physical millimetre accuracy certification.",
        ],
    )
    diagnosis = build_insufficient_diagnosis(summary, frames, left, right, args)
    if diagnosis is not None:
        summary["diagnosis"] = diagnosis
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "board_detection.json").write_text(
        json.dumps(
            dict(config=board_config, frames=board_audits),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    match_fields = [
        "left_timestamp_ns",
        "right_timestamp_ns",
        "u_left",
        "v_left",
        "u_right",
        "v_right",
        "board_id",
        "grid_i",
        "grid_j",
    ]
    with (args.output / "matches.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=match_fields)
        writer.writeheader()
        writer.writerows({key: p[key] for key in match_fields} for p in points)
    write_outputs(args.output, summary, frames, points, visualizations=visualizations)
    if args.annotate_calibration_xml:
        annotate_calibration_xml(args.calibration, summary, input_calibration_sha256)
    print(
        json.dumps(
            dict(status=summary["status"], **stats), ensure_ascii=False, indent=2
        )
    )
    return {"PASS": 0, "FAIL": 1, "INSUFFICIENT_DATA": 2}[summary["status"]]


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, ET.ParseError, ImportError, cv2.error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
