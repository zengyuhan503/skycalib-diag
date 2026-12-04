#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E2 转换诊断：不跑真实转换，直接回答"转换会在哪一步失败、因为什么"。

复刻 e2calib_converter 的两道闸门（与 e2c_convert/cli.py 退出码对齐）：
  闸门 1 validate（结构校验，对应转换退出码 1）：
    ID.txt、qvr/misc.txt、Sensors 存在；每相机 Frame 数=图像数、filename=timestamp、
    引用文件存在、P5 PGM 头校验、时间戳无负值
  闸门 2 preflight（转换前置，对应退出码 3/4/5）：
    3 = 相机与 IMU 时钟域不重叠；4 = accel/gyro 采样断层 >500ms；5 = 开头静止段 <4s

输出：哪个闸门会因什么原因拒绝转换；全部通过则 PASS（数据集可通过转换预检）。
视频完整性（ffprobe 损坏定位）属第二期（e2_raw 视频类数据集）。

退出码: 0=PASS/WARN, 1=FAIL, 2=ERROR
"""
import math
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, render_report

GAP_LIMIT_NS = 500_000_000
STILL_WINDOW_S = 4.0
GYRO_MOVE_THRESHOLD = 0.1
MOVE_FRACTION_LIMIT = 0.05

# 退出码 → 含义（与 e2c_convert/cli.py 对齐）
GATE_MEANING = {
    1: "validate 结构校验不合格",
    3: "preflight：相机与 IMU 时钟域不重叠",
    4: "preflight：accel/gyro 采样断层 >500ms",
    5: "preflight：开头静止段不足 4s",
}


def pgm_ok(path):
    try:
        with open(path, "rb") as f:
            return bool(re.match(rb"^P5\s", f.read(8)))
    except OSError:
        return False


def main():
    parser = base_parser("e2_convert", __doc__)
    args = parser.parse_args()

    summary = Summary(point_id="e2_convert")
    caps = ds.discover_captures(args.dataset)
    if not caps:
        summary.error("DATASET_NOT_FOUND", "未找到采集数据；e2_raw 视频类数据集的完整性诊断在第二期")
        summary.write(args.output)
        render_report("E2 转换诊断", summary, [], args.output)
        return summary.exit_code

    gates, problems = [], []

    def gate(capture, gate_name, exit_code, verdict, detail=""):
        gates.append({"capture": capture, "gate": gate_name, "exit_code": exit_code,
                      "verdict": verdict, "detail": detail})
        if verdict != "PASS":
            problems.append({"capture": capture, "check": gate_name, "severity": verdict,
                             "detail": f"转换会以退出码 {exit_code} 拒绝：{detail}"})

    for cap in caps:
        cn = cap.path.name

        # ── 闸门 1：validate ──
        v1_details = []
        if not (cap.path / "ID.txt").is_file():
            v1_details.append("missing ID.txt")
        if not (cap.path / "qvr" / "misc.txt").is_file():
            v1_details.append("missing qvr/misc.txt")
        sensors_dir = cap.path / "Sensors"
        accel = sensors_dir / "accelerometer_0.xml"
        gyro = sensors_dir / "gyroscope_0.xml"
        for f in (accel, gyro):
            if not f.is_file():
                v1_details.append(f"missing Sensors/{f.name}")
        for meta in sorted(cap.path.glob("Camera*/MetaInfo.xml")):
            cam_dir = meta.parent
            frames = list(ET.parse(meta).getroot().iter("Frame"))
            files = {p.name: p for p in cam_dir.iterdir()
                     if p.suffix.lower() in ds.IMG_EXTS}
            if len(frames) != len(files):
                v1_details.append(f"{cam_dir.name}: Frame {len(frames)} != 图像 {len(files)}")
            for fr in frames:
                fn, ts = fr.get("filename"), fr.get("timestamp")
                if fn not in files:
                    v1_details.append(f"{cam_dir.name}: 引用 {fn} 缺失")
                    break
                if Path(fn).stem != str(ts):
                    v1_details.append(f"{cam_dir.name}: {fn} filename != timestamp")
                    break
                try:
                    if int(ts) < 0:
                        v1_details.append(f"{cam_dir.name}: 负时间戳 {ts}")
                        break
                except (TypeError, ValueError):
                    v1_details.append(f"{cam_dir.name}: 非法时间戳 {ts}")
                    break
            sample = next(iter(files.values()), None)
            if sample is not None and not pgm_ok(sample):
                v1_details.append(f"{cam_dir.name}: {sample.name} 非 P5 PGM")
        gate(cn, "闸门1 validate", 1, "FAIL" if v1_details else "PASS",
             "；".join(v1_details))

        # ── 闸门 2：preflight ──
        # 3) 时钟域重叠
        cam_min = cam_max = None
        for s in cap.streams.values():
            ts = [f.timestamp for f in s.frames]
            if ts:
                cam_min = ts[0] if cam_min is None else min(cam_min, ts[0])
                cam_max = ts[-1] if cam_max is None else max(cam_max, ts[-1])
        clock_detail = ""
        for key, ss in cap.sensors.items():
            if not ss.samples or cam_min is None:
                continue
            imu_min, imu_max = ss.samples[0][0], ss.samples[-1][0]
            if min(cam_max, imu_max) <= max(cam_min, imu_min):
                clock_detail = f"{key} [{imu_min},{imu_max}] 与相机 [{cam_min},{cam_max}] 无重叠"
                break
        gate(cn, "闸门2-3 时钟域重叠", 3, "FAIL" if clock_detail else "PASS", clock_detail)

        # 4) IMU 断层
        gap_detail = ""
        for key in ("accelerometer_0", "gyroscope_0"):
            ss = cap.sensors.get(key)
            if not ss or len(ss.samples) < 2:
                continue
            ts = [s[0] for s in ss.samples]
            for a, b in zip(ts, ts[1:]):
                if b - a > GAP_LIMIT_NS:
                    gap_detail = f"{key} 断层 {((b - a)) / 1e6:.0f}ms（{a} → {b}）"
                    break
            if gap_detail:
                break
        gate(cn, "闸门2-4 IMU 断层", 4, "FAIL" if gap_detail else "PASS", gap_detail)

        # 5) 开头静止段
        still_detail = ""
        gyro_ss = cap.sensors.get("gyroscope_0")
        if gyro_ss and len(gyro_ss.samples) > 10:
            t0 = gyro_ss.samples[0][0]
            win = [s for s in gyro_ss.samples if s[0] <= t0 + int(STILL_WINDOW_S * 1e9)]
            if len(win) >= 10:
                omegas = [math.sqrt(s[1] ** 2 + s[2] ** 2 + s[3] ** 2) for s in win]
                moving = sum(1 for o in omegas if o > GYRO_MOVE_THRESHOLD)
                if moving / len(win) > MOVE_FRACTION_LIMIT:
                    still_detail = (f"开头 4s 中 {moving}/{len(win)} 样本角速度超 "
                                    f"{GYRO_MOVE_THRESHOLD} rad/s，峰值 {max(omegas):.3f}")
        gate(cn, "闸门2-5 开头静止段", 5, "FAIL" if still_detail else "PASS", still_detail)

    fails = [g for g in gates if g["verdict"] == "FAIL"]
    if fails:
        first = min(fails, key=lambda g: g["exit_code"])
        summary.fail("CONVERT_GATE_REJECTED",
                     f"转换会在 {first['gate']} 被拒绝（{GATE_MEANING[first['exit_code']]}）："
                     f"{first['detail']}" + (f"；另有 {len(fails) - 1} 个闸门不合格" if len(fails) > 1 else ""),
                     "按闸门明细修复后重新采集；validate 类问题多为采集/拉取链路，preflight 类问题多为采集方式/时间配置。")
    summary.stats = {"captures": len(caps), "gates": len(gates), "fail": len(fails)}
    summary.problems = problems

    sections = [
        "<div class='card'><h2>转换闸门逐项判定</h2>" + data_table([
            {"采集": g["capture"], "闸门": g["gate"], "退出码": g["exit_code"],
             "判定": g["verdict"], "明细": g["detail"] or "—"} for g in gates
        ]) + "<p>退出码与 e2c_convert/cli.py 对齐：1=validate 结构校验，3=时钟域不重叠，"
        "4=IMU 断层，5=开头非静止。转换按 1→3→4→5 顺序短路，排在前面的闸门先拒绝。</p></div>",
        "<div class='card'><h2>问题集合</h2>" + data_table(problems) + "</div>",
    ]
    summary.write(args.output)
    render_report("E2 转换诊断", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
