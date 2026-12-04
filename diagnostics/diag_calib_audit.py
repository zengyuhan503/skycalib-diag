#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标定结果复核：包装 vendor 的 parse_calib.py，对 device_calibration.xml + Calib.log 做全面判定。

输入目录需包含 device_calibration.xml（数据集根目录或标定结果目录均可；自动识别）。
覆盖错误码（与 factory 产线 parse_calib 阈值同源）：
  M10/M86-M91 内参 RMS、M11 联合第一阶段、M12 联合标定 RMS、M42 RSPrior、
  M13/M103 accel bias、M14 gyro bias、M15/M16 IMUNoise、M17/M92-M97 检测率、
  M18/M19/M70/M71 基线与分量、M20/M72/M73 双目角度、M43 焦距一致性、M03 多项不合格。

退出码: 0=PASS, 1=FAIL, 2=INSUFFICIENT_DATA/ERROR
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.contract import Summary, base_parser
from common.report import data_table, kv_table, render_report

PARSE_SCRIPT = Path(__file__).resolve().parent / "vendor" / "parse_calib" / "parse_calib.py"

# parse_calib 退出码 → (reason_code, 含义, 关联错误码)
EXIT_MAP = {
    2: ("MULTI_FAIL", "标定结果多项不合格", ["M03"]),
    20: ("INTRINSIC_RMS_EXCEEDED", "摄像头内参 RMS 超阈值", ["M10", "M86", "M87", "M88", "M89", "M90", "M91"]),
    21: ("FULL_EXT_RMS_EXCEEDED", "Full-Extrinsics+Intrinsics-Extrinsics 阶段 RMS 超阈值", ["M11"]),
    22: ("JOINT_RMS_EXCEEDED", "联合标定 RMS 超阈值", ["M12"]),
    23: ("ACCEL_BIAS_EXCEEDED", "加速度计 bias 超阈值", ["M13", "M103"]),
    24: ("GYRO_BIAS_EXCEEDED", "陀螺仪 bias 超阈值", ["M14"]),
    25: ("IMUNOISE_MISSING", "标定结果缺少 IMUNoise 节点", ["M15"]),
    26: ("IMUNOISE_FIELD_MISSING", "IMUNoise 缺少必填字段", ["M16"]),
    27: ("DETECTION_RATE_LOW", "标定板检测率过低", ["M17", "M92", "M93", "M94", "M95", "M96", "M97"]),
    28: ("RGB_BASELINE_OUT", "RGB 双目基线距离超阈值", ["M18"]),
    29: ("RGB_COMPONENT_OUT", "RGB 双目基线分量超阈值", ["M19", "M70", "M71"]),
    30: ("RGB_ANGLE_OUT", "RGB 双目角度超阈值", ["M20", "M72", "M73"]),
    31: ("RSPRIOR_RMS_EXCEEDED", "联合标定第一阶段（RSPrior）RMS 超阈值", ["M42"]),
    32: ("FOCAL_CONSISTENCY_POOR", "同组相机焦距一致性不合格", ["M43"]),
}


def find_result_dir(dataset: Path) -> Path | None:
    for cand in [dataset, dataset / "qvrdataset"]:
        if (cand / "device_calibration.xml").is_file():
            return cand
    return None


def main():
    parser = base_parser("calib_audit", __doc__)
    parser.add_argument("--result-dir", type=Path, default=None,
                        help="标定结果目录（默认自动识别：数据集根目录或 qvrdataset/ 子目录）")
    args = parser.parse_args()
    summary = Summary(point_id="calib_audit")

    result_dir = args.result_dir or find_result_dir(args.dataset)
    if result_dir is None:
        summary.error("CALIBRATION_NOT_FOUND",
                      "未找到 device_calibration.xml（--result-dir 指定标定结果目录）")
        summary.write(args.output)
        render_report("标定结果复核", summary, [], args.output)
        return summary.exit_code
    if not (result_dir / "Calib.log").is_file():
        summary.insufficient("CALIB_LOG_MISSING",
                             "找到 device_calibration.xml 但缺少 Calib.log，无法复核标定过程指标。",
                             "请提供完整标定结果目录（含 Calib.log）。")
        summary.write(args.output)
        render_report("标定结果复核", summary, [], args.output)
        return summary.exit_code

    # 复制到输出目录再跑，避免 parsed_report.txt 写进用户的数据集目录
    native_out = args.output / "native"
    native_out.mkdir(parents=True, exist_ok=True)
    for name in ("device_calibration.xml", "Calib.log", "CalibCheck.log"):
        src = result_dir / name
        if src.is_file():
            shutil.copy2(src, native_out / name)

    proc = subprocess.run(
        [sys.executable, str(PARSE_SCRIPT), "--dir", str(native_out), "--json-output"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")

    json_path = native_out / "calib_parse_report.json"
    data = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else None
    code = proc.returncode

    if data is None or (code not in EXIT_MAP and code != 0):
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-5:])
        summary.error("PARSE_RUN_ERROR", f"标定结果解析失败（退出码 {code}）：{tail}")
        summary.write(args.output)
        render_report("标定结果复核", summary, [], args.output)
        return summary.exit_code

    fail_codes = data.get("fail_codes") or []
    results = data.get("results") or {}

    if code == 0:
        summary.status = "PASS"
        summary.message = "内参 RMS、联合标定 RMS、IMU bias、检测率、RGB 双目几何、焦距一致性全部合格。"
    else:
        reason, desc, mcodes = EXIT_MAP[code]
        detail = "、".join(str(c) for c in fail_codes) if fail_codes else desc
        summary.fail(reason, f"{desc}（FAIL_CODES: {detail}）。",
                     "逐项按关联错误码处理：内参/检测率类先擦镜头重拍；基线/角度类检查装配后重标；"
                     "IMU bias 类交叉「IMU 静态偏置与噪声」确认硬件问题。")
        summary.stats["related_codes"] = mcodes

    summary.stats.update({
        "result_dir": str(result_dir),
        "overall": data.get("overall"),
        "fail_codes": fail_codes,
    })
    intr = results.get("intrinsic") or []
    if intr:
        worst = max(intr, key=lambda r: r.get("rms", 0) / (r.get("threshold") or 1))
        summary.stats["worst_intrinsic_rms"] = worst.get("rms")

    # ── 报告 ──
    sections = ["<div class='card'><h2>总览</h2>" + kv_table([
        ("结果目录", str(result_dir)),
        ("总评", data.get("overall", "—")),
        ("FAIL_CODES", "、".join(str(c) for c in fail_codes) or "无"),
    ]) + "</div>"]

    if intr:
        sections.append(
            "<div class='card'><h2>内参 RMS（逐相机）</h2>" + data_table([
                {"相机": r.get("camera"), "RMS px": r.get("rms"),
                 "阈值 px": r.get("threshold"), "判定": r.get("result")}
                for r in intr]) +
            "<p>Tracking &gt;0.5px / RGB &gt;1.3px 即超阈值（M10/M86-M91）。</p></div>")

    ext = results.get("extrinsic") or []
    if ext:
        sections.append("<div class='card'><h2>外参/联合标定阶段 RMS</h2>" + data_table([
            {"阶段": r.get("stage"), "RMS px": r.get("rms"),
             "阈值 px": r.get("threshold"), "判定": r.get("result")}
            for r in ext]) + "</div>")

    sections.append(
        "<div class='card'><h2>完整解析报告（产线同源）</h2>"
        "<p><a href='native/parsed_report.txt'>parsed_report.txt</a> — 与产线 CheckResult 完全一致的逐项报告"
        "（含 IMU bias、IMUNoise、检测率、RGB 双目基线/角度、同组一致性）。</p>"
        "<ul><li><a href='native/calib_parse_report.json'>calib_parse_report.json</a> — 机器可读 JSON</li></ul></div>")

    summary.write(args.output)
    render_report("标定结果复核", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
