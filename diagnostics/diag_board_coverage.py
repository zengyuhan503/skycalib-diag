#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标定板检测与视野覆盖：检测成功率、apex 可见率、覆盖热力图、失败原因。

判定逻辑（对齐 EGO 采集门限与 rgb_board_detector 检测器）：
  - 抽样 ≤60 帧/路，detect_boards 独立检测每帧标记点阵板
  - 检测率 = 检出 ≥1 块板（点数 ≥ min_points）的帧占比
  - apex 可见率 = 标记身份（A/B）成功解析的帧占比；< 55% → FAIL（对齐 EGO 55% 门限）
  - 覆盖热力图：所有检出格点按图像 12×8 网格累计，暴露"只在视野一角采到板"的偏科采集
  - 失败原因统计：insufficient_raw_blobs / no_marker_seeds / marker_identity_unresolved /
    lattice_recovery_failed / insufficient_size_filtered_dots（中文对照）

退出码: 0=PASS/WARN, 1=FAIL, 2=数据不足/ERROR
"""
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, render_report, svg_chart

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor" / "rgb_epipolar"))
from rgb_board_detector import detect_boards  # noqa: E402

MAX_SAMPLE = 60
DETECT_RATE_MIN = 0.55
GRID_COLS, GRID_ROWS = 12, 8

REASON_CN = {
    "insufficient_raw_blobs": "圆点数量不足（曝光/模糊/距离过远）",
    "insufficient_size_filtered_dots": "圆点尺寸过滤后不足",
    "no_marker_seeds": "未找到标记点种子",
    "marker_identity_unresolved": "A/B 标记身份无法确认",
    "lattice_recovery_failed": "点阵网格恢复失败（遮挡/污损/角度过大）",
    None: "未记录",
}


def load_board_config(dataset: Path):
    """Target-config.xml 的 DotPattern（与 evaluate_rgb_epipolar 同源约定：
    rows=dotsX、cols=dotsY、apex=(apexDotIndexX, apexDotIndexY)），缺省 48×24。"""
    for cand in [dataset / "Target-config.xml", dataset.parent / "Target-config.xml"]:
        if cand.is_file():
            text = cand.read_text(encoding="utf-8", errors="replace")
            text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
            p = ET.fromstring(text).find(".//DotPattern")
            if p is not None:
                return (int(p.get("dotsX")), int(p.get("dotsY")),
                        (int(p.get("apexDotIndexX")), int(p.get("apexDotIndexY"))))
    return (48, 24, (23, 13))


import re  # noqa: E402  (Target-config 注释清理用)


def read_gray(path):
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def analyze_stream(stream, board_cfg):
    rows, cols, apex = board_cfg
    frames = stream.frames
    idx = np.linspace(0, len(frames) - 1, min(MAX_SAMPLE, len(frames)), dtype=int)
    sampled = [frames[i] for i in idx]
    w, h = stream.roi[2], stream.roi[3]
    heat = np.zeros((GRID_ROWS, GRID_COLS), dtype=int)
    detected_series, reasons = [], []
    n_visible = n_apex = n_ok = 0
    for fr in sampled:
        img = read_gray(stream.cam_dir / fr.filename)
        if img is None:
            detected_series.append(None)
            reasons.append("decode_error")
            continue
        x, y, rw, rh = stream.roi
        img = img[y:y + rh, x:x + rw]
        boards, audit = detect_boards(img, rows=rows, cols=cols, apex=apex, min_points=25)
        visible = any(b["points"] >= 25 for b in audit["boards"])
        apex_ok = bool(boards)
        detected_series.append(1 if visible else 0)
        if visible:
            n_visible += 1
            for b in boards:
                pts = np.array(list(b["candidates"][0]["grid"].values()))
                gx = np.clip((pts[:, 0] / max(w, 1) * GRID_COLS).astype(int), 0, GRID_COLS - 1)
                gy = np.clip((pts[:, 1] / max(h, 1) * GRID_ROWS).astype(int), 0, GRID_ROWS - 1)
                for cx, cy in zip(gx, gy):
                    heat[cy, cx] += 1
        else:
            reasons.append(audit["failure_reason"])
        if apex_ok:
            n_apex += 1
        n_ok += 1
    n = max(n_ok, 1)
    return {
        "name": stream.name,
        "sampled": len(sampled), "valid": n_ok,
        "detect_rate": n_visible / n,
        "apex_rate": n_apex / n,
        "reasons": Counter(reasons),
        "series": detected_series,
        "heat": heat,
    }


def heat_table(heat, w, h):
    total = heat.sum() or 1
    cells = []
    for r in range(GRID_ROWS):
        row = []
        for c in range(GRID_COLS):
            v = heat[r, c]
            alpha = min(v / max(total * 0.05, 1), 1.0)
            bg = f"rgba(37,99,235,{alpha:.2f})" if v else "#f3f4f6"
            fg = "#fff" if alpha > 0.5 else "#111827"
            row.append(f"<td style='background:{bg};color:{fg};text-align:center;width:7%'>{v or ''}</td>")
        cells.append("<tr>" + "".join(row) + "</tr>")
    return (f"<table style='width:100%;border-collapse:collapse;font-size:11px'>{''.join(cells)}</table>"
            f"<p>格点累计命中次数（图像 {w}×{h} 归一化为 {GRID_COLS}×{GRID_ROWS} 网格）。"
            "大片空白 = 该区域从未采到标定板，标定约束覆盖不全。</p>")


def main():
    parser = base_parser("board_coverage", __doc__)
    args = parser.parse_args()

    summary = Summary(point_id="board_coverage")
    caps = ds.discover_captures(args.dataset)
    rgb_caps = [c for c in caps if ds.rgb_streams(c)[0] and ds.rgb_streams(c)[1]]
    if not rgb_caps:
        summary.error("RGB_STREAMS_NOT_FOUND", "未找到含 rgb-left/rgb-right 的采集会话")
        summary.write(args.output)
        render_report("标定板检测与视野覆盖", summary, [], args.output)
        return summary.exit_code

    board_cfg = load_board_config(args.dataset)
    rows, problems, charts = [], [], []
    for cap in rgb_caps:
        left, right = ds.rgb_streams(cap)
        for stream in (left, right):
            r = analyze_stream(stream, board_cfg)
            r["capture"] = cap.path.name
            rows.append(r)
            charts.append((f"{r['name']} 检出", r["series"], "#2563eb"))
            if r["detect_rate"] < DETECT_RATE_MIN:
                problems.append({
                    "capture": cap.path.name, "cam": r["name"], "check": "检测率不足",
                    "detail": f"{r['detect_rate'] * 100:.1f}% < {DETECT_RATE_MIN:.0%}"
                              f"（{int(r['detect_rate'] * r['valid'])}/{r['valid']} 帧检出）",
                    "severity": "FAIL",
                })
            if r["apex_rate"] < DETECT_RATE_MIN:
                problems.append({
                    "capture": cap.path.name, "cam": r["name"], "check": "apex可见率不足",
                    "detail": f"{r['apex_rate'] * 100:.1f}% < {DETECT_RATE_MIN:.0%}",
                    "severity": "FAIL",
                })
            for reason, cnt in r["reasons"].most_common():
                problems.append({
                    "capture": cap.path.name, "cam": r["name"], "check": "检测失败原因",
                    "detail": f"{REASON_CN.get(reason, reason)} ×{cnt}",
                    "severity": "WARN",
                })

    fails = [p for p in problems if p["severity"] == "FAIL"]
    warns = [p for p in problems if p["severity"] == "WARN"]
    if fails:
        summary.fail("BOARD_DETECTION_RATE_LOW",
                     "；".join(f"{p['capture']} {p['cam']} {p['check']}：{p['detail']}" for p in fails),
                     "检测率不足 55% 时标定求解直接失败（EGO 门限）。按失败原因处理："
                     "曝光/模糊 → 见图像质量；遮挡/角度 → 调整采集动作；污损 → 检查标定板。")
        summary.links.append({"point_id": "image_quality", "hint": "图像质量（排查曝光/模糊）"})
    elif warns:
        summary.warn("BOARD_DETECTION_PARTIAL",
                     f"检测率达标但存在 {len(warns)} 类失败原因（详见问题集合）",
                     "失败帧多为边缘段，通常不影响判定；持续同一原因需针对性排查。")
    summary.stats = {"captures": len(rgb_caps), "streams": len(rows),
                     "board_config": {"rows": board_cfg[0], "cols": board_cfg[1], "apex": board_cfg[2]},
                     "fail": len(fails), "warn": len(warns)}
    summary.problems = problems

    sections = [
        "<div class='card'><h2>检测概览（抽样）</h2>" + data_table([
            {"采集": r["capture"], "相机": r["name"], "抽样帧": r["sampled"],
             "检测率": f"{r['detect_rate'] * 100:.1f}%",
             "apex 可见率": f"{r['apex_rate'] * 100:.1f}%",
             "失败原因": "；".join(f"{REASON_CN.get(k, k)}×{v}" for k, v in r["reasons"].most_common(2)) or "无"}
            for r in rows
        ]) + f"<p>板配置 {board_cfg[0]}×{board_cfg[1]}，apex {board_cfg[2]}；门限：检测率/apex 可见率 ≥ 55%。</p></div>",
        "<div class='card'><h2>逐帧检出时间线（1=检出）</h2>"
        + svg_chart(charts, x_label="抽样帧序号")
        + "<p>连续 0 段 = 标定板出视野或图像不可用的采集段。</p></div>",
    ]
    for r in rows:
        sections.append(
            f"<div class='card'><h2>视野覆盖热力图 · {r['capture']} · {r['name']}</h2>"
            + heat_table(r["heat"], 1, 1) + "</div>")
    sections.append("<div class='card'><h2>问题集合</h2>" + data_table(problems) + "</div>")
    summary.write(args.output)
    render_report("标定板检测与视野覆盖", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
