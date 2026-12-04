#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""极线检查（复验器）：包装 vendor 的 evaluate_rgb_epipolar.py。

职责：
  - 自动定位标定 XML（默认数据集根目录 device_calibration.xml，可 --calibration 覆盖）
  - 自动选择含 rgb-left+rgb-right 的采集会话（多会话数据集默认第一个，可 --capture 指定）
  - 支持 --left-offset-ms/--right-offset-ms 复跑（时间对齐诊断给出 offset 建议后复验）
  - 把原生 summary.json 映射到统一契约，报告链接原生详细报告（逐点/逐帧/可视化全保留）

退出码: 0=PASS, 1=FAIL, 2=INSUFFICIENT_DATA/ERROR
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, kv_table, render_report

EVAL_SCRIPT = Path(__file__).resolve().parent / "vendor" / "rgb_epipolar" / "evaluate_rgb_epipolar.py"


def find_calibration(dataset: Path) -> Path | None:
    for cand in [dataset / "device_calibration.xml",
                 dataset / "qvrdataset" / "device_calibration.xml"]:
        if cand.is_file():
            return cand
    return None


def rgb_capture(caps, capture_arg=None):
    """选择含 rgb-left+rgb-right 的采集会话。"""
    for cap in caps:
        if capture_arg and cap.path.name != capture_arg:
            continue
        left, right = ds.rgb_streams(cap)
        if left and right:
            return cap
    return None


def main():
    parser = base_parser("epipolar", __doc__)
    parser.add_argument("--calibration", type=Path, default=None,
                        help="被评价的 device_calibration.xml（默认数据集根目录自带）")
    parser.add_argument("--capture", default=None, help="多会话数据集时指定采集目录名")
    parser.add_argument("--left-offset-ms", type=float, default=0.0,
                        help="左 RGB 时间戳偏移（时间对齐诊断的复验参数）")
    parser.add_argument("--right-offset-ms", type=float, default=0.0,
                        help="右 RGB 时间戳偏移")
    parser.add_argument("--max-time-gap-ms", type=float, default=1.0)
    parser.add_argument("--median-threshold-px", type=float, default=1.0)
    parser.add_argument("--p95-threshold-px", type=float, default=1.5)
    args = parser.parse_args()

    summary = Summary(point_id="epipolar")
    dataset = args.dataset

    cal = args.calibration or find_calibration(dataset)
    if cal is None:
        summary.error("CALIBRATION_NOT_FOUND",
                      "未找到 device_calibration.xml（--calibration 指定或放在数据集根目录）")
        summary.write(args.output)
        render_report("极线检查", summary, [], args.output)
        return summary.exit_code

    caps = ds.discover_captures(dataset)
    cap = rgb_capture(caps, args.capture)
    if cap is None:
        summary.error("RGB_STREAMS_NOT_FOUND", "未找到含 rgb-left/rgb-right 的采集会话")
        summary.write(args.output)
        render_report("极线检查", summary, [], args.output)
        return summary.exit_code

    native_out = args.output / "native"
    cmd = [
        sys.executable, str(EVAL_SCRIPT),
        "--dataset", str(cap.path),
        "--calibration", str(cal),
        "--output", str(native_out),
        "--max-time-gap-ms", str(args.max_time_gap_ms),
        "--left-offset-ms", str(args.left_offset_ms),
        "--right-offset-ms", str(args.right_offset_ms),
        "--median-threshold-px", str(args.median_threshold_px),
        "--p95-threshold-px", str(args.p95_threshold_px),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    native_summary = None
    native_file = native_out / "summary.json"
    if native_file.is_file():
        native_summary = json.loads(native_file.read_text(encoding="utf-8"))

    if native_summary is None:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-5:])
        summary.error("EPOLAR_RUN_ERROR", f"极线评估脚本未产出结果：{tail}")
        summary.write(args.output)
        render_report("极线检查", summary, [], args.output)
        return summary.exit_code

    status = native_summary.get("status", "ERROR")
    stats = native_summary.get("statistics") or {}
    required = native_summary.get("required") or {}
    diagnosis = native_summary.get("diagnosis") or {}
    pairing = native_summary.get("time_pairing") or {}

    # ── 契约映射 ──
    if status == "PASS":
        summary.status = "PASS"
        summary.message = (f"极线误差 median {stats.get('median_px')}px、p95 {stats.get('p95_px')}px，"
                           f"满足 median<{args.median_threshold_px} 且 p95<{args.p95_threshold_px}。")
    elif status == "FAIL":
        med_ex = stats.get("median_px") is not None and stats["median_px"] >= args.median_threshold_px
        p95_ex = stats.get("p95_px") is not None and stats["p95_px"] >= args.p95_threshold_px
        parts = []
        if med_ex:
            parts.append(f"median {stats['median_px']:.3f}px ≥ 阈值 {args.median_threshold_px}px")
        if p95_ex:
            parts.append(f"p95 {stats['p95_px']:.3f}px ≥ 阈值 {args.p95_threshold_px}px")
        summary.fail(
            "EPOLAR_STATS_EXCEEDED",
            "极线误差超标：" + "；".join(parts or ["统计超标"]) + f"（有效点 {stats.get('count')}）。",
            "逐点误差集合见原生详细报告 points.csv；超标点集中在运动帧时，"
            "先跑「RGB 同步根因判定」排除曝光异步，再考虑标定几何问题。",
        )
        summary.links.append({"point_id": "rgb_sync", "hint": "RGB 同步根因判定"})
    elif status == "INSUFFICIENT_DATA":
        reason = diagnosis.get("reason_code", "INSUFFICIENT_DATA")
        summary.insufficient(
            reason,
            diagnosis.get("message", "数据覆盖不足，无法形成可信判定"),
            "按诊断建议处理后重测；时间戳配对问题先看「全相机时间对齐矩阵」。",
        )
        summary.links.append({"point_id": "time_alignment", "hint": "全相机时间对齐矩阵"})
    else:
        summary.error("EPOLAR_RUN_ERROR", "极线评估脚本异常退出：" +
                      "\n".join((proc.stderr or "").strip().splitlines()[-3:]))

    summary.stats = {
        "capture": cap.path.name,
        "calibration": str(cal),
        "median_px": stats.get("median_px"), "p95_px": stats.get("p95_px"),
        "max_px": stats.get("max_px"), "valid_points": stats.get("count"),
        "evaluated_frames": native_summary.get("evaluated_frames"),
        "coverage_eligible_frames": native_summary.get("coverage_eligible_frames"),
        "paired_frames": native_summary.get("paired_frames"),
        "offset_applied_ms": {"left": args.left_offset_ms, "right": args.right_offset_ms},
    }
    if diagnosis.get("suggested_right_offset_ms") is not None:
        summary.stats["suggested_right_offset_ms"] = diagnosis["suggested_right_offset_ms"]

    # ── 报告 ──
    def fmt(v, digits=3):
        return f"{v:.{digits}f}" if isinstance(v, (int, float)) else ("—" if v is None else str(v))

    sections = [
        "<div class='card'><h2>本次实际数据</h2>" + kv_table([
            ("采集会话", cap.path.name),
            ("标定 XML", cal.name),
            ("应用偏移（left / right）", f"{args.left_offset_ms} / {args.right_offset_ms} ms"),
            ("配对阈值", f"≤ {pairing.get('max_gap_ms', args.max_time_gap_ms)} ms"),
            ("输入帧（左 / 右）", f"{(native_summary.get('input_frames') or {}).get('left', '—')} / "
                                  f"{(native_summary.get('input_frames') or {}).get('right', '—')}"),
            ("可配对帧", native_summary.get("paired_frames", "—")),
            ("尝试检测帧", native_summary.get("evaluated_frames", "—")),
            ("有效帧（实测 / 门槛）", f"{native_summary.get('coverage_eligible_frames', '—')} / "
                                      f"{required.get('min_frames', '—')}"),
            ("总有效点（实测 / 门槛）", f"{stats.get('count', '—')} / {required.get('min_points', '—')}"),
        ]) + "</div>",
        "<div class='card'><h2>极线误差统计（原始图像像素）</h2>" + data_table([
            {"统计量": "median", "实测 px": fmt(stats.get("median_px")),
             "阈值 px": f"< {args.median_threshold_px}",
             "单项结果": ("符合" if isinstance(stats.get("median_px"), float)
                          and stats["median_px"] < args.median_threshold_px else "不符合")},
            {"统计量": "p95", "实测 px": fmt(stats.get("p95_px")),
             "阈值 px": f"< {args.p95_threshold_px}",
             "单项结果": ("符合" if isinstance(stats.get("p95_px"), float)
                          and stats["p95_px"] < args.p95_threshold_px else "不符合")},
            {"统计量": "max（仅记录）", "实测 px": fmt(stats.get("max_px")),
             "阈值 px": "—", "单项结果": "—"},
        ]) + "<p>一阶对称点到畸变极线曲线距离。FAIL 不能单独归因为标定错误：曝光异步、"
        "运动模糊、误匹配也会增大误差。</p></div>",
    ]
    if diagnosis:
        sections.append(
            "<div class='card'><h2>失败原因诊断</h2>" + data_table([
                {"项": "reason_code", "值": diagnosis.get("reason_code", "—")},
                {"项": "诊断", "值": diagnosis.get("message", "—")},
                {"项": "实测相位差中位", "值": (f"{diagnosis['timestamp_gap_median_ms']:.2f} ms"
                                            if diagnosis.get("timestamp_gap_median_ms") is not None else "—")},
                {"项": "建议 right_offset_ms", "值": diagnosis.get("suggested_right_offset_ms", "—")},
            ]) + "</div>")
    sections.append(
        "<div class='card'><h2>原生详细报告（完整证据）</h2>"
        "<p><a href='native/report.html'>打开原生详细报告</a> — 含逐帧结果、逐点误差集合 points.csv、"
        "误差 CDF 分布、标定板检测与极线可视化图、板检测审计 board_detection.json。</p>"
        "<ul><li><a href='native/points.csv'>points.csv</a> — 逐点误差集合</li>"
        "<li><a href='native/frames.csv'>frames.csv</a> — 逐帧结果</li>"
        "<li><a href='native/summary.json'>summary.json</a> — 完整原生 JSON</li></ul></div>")
    summary.write(args.output)
    render_report("极线检查", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
