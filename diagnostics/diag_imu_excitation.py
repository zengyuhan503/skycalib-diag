#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运动激励充分性：从陀螺数据判定旋转覆盖与角加速度是否满足标定可观性。

判定项：
  - M105 采集旋转不足：各轴累计转角（Σ|ω|dt）< 45° → 该轴激励不足。
    XRCalib 的 IMU 参数可观性要求各轴向充分转动，单轴缺转会导致外参/bias 不可观。
  - M107 采集角加速度过低：全程最大角加速度 < 1.5 rad/s² → 陀螺刻度因子不可观。
  - M106 采集深度变化不足：需图像信息，本点不判定，见「标定板覆盖」的目标尺度分布。

退出码: 0=PASS, 1=FAIL, 2=INSUFFICIENT_DATA/ERROR
"""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, kv_table, render_report, svg_chart

MIN_ROTATION_DEG = 45.0      # 每轴累计转角下限
MIN_ANG_ACCEL = 1.5          # rad/s²，角加速度峰值下限


def main():
    parser = base_parser("imu_excitation", __doc__)
    parser.add_argument("--capture", default=None, help="多会话数据集时指定采集目录名")
    args = parser.parse_args()
    summary = Summary(point_id="imu_excitation")

    caps = ds.discover_captures(args.dataset)
    cap = next((c for c in caps if not args.capture or c.path.name == args.capture), None)
    if cap is None or "gyroscope_0" not in cap.sensors:
        summary.error("IMU_DATA_MISSING", "未找到陀螺仪数据（P12：检查数据集 Sensors/ 目录）")
        summary.write(args.output)
        render_report("运动激励充分性", summary, [], args.output)
        return summary.exit_code

    samples = cap.sensors["gyroscope_0"].samples
    if len(samples) < 100:
        summary.insufficient("IMU_DATA_MISSING", f"陀螺仪样本过少（{len(samples)}），无法评估运动激励")
        summary.write(args.output)
        render_report("运动激励充分性", summary, [], args.output)
        return summary.exit_code

    # 每轴累计转角（去零偏：全程均值近似，避免积分漂移计入转角）
    bias = [statistics.fmean(s[i] for s in samples) for i in (1, 2, 3)]
    rot_deg = [0.0, 0.0, 0.0]
    max_ang_accel = 0.0
    duration_s = (samples[-1][0] - samples[0][0]) / 1e9
    for prev, cur in zip(samples, samples[1:]):
        dt = (cur[0] - prev[0]) / 1e9
        if dt <= 0 or dt > 0.5:  # 断层不积分（断层问题归 imu_timing 管）
            continue
        for k in range(3):
            w = (prev[k + 1] + cur[k + 1]) / 2 - bias[k]
            rot_deg[k] += abs(w) * dt * 180 / math.pi
        # 角加速度（模长差商）
        n1 = math.sqrt(sum(prev[i] ** 2 for i in (1, 2, 3)))
        n2 = math.sqrt(sum(cur[i] ** 2 for i in (1, 2, 3)))
        max_ang_accel = max(max_ang_accel, abs(n2 - n1) / dt)

    rot_fail = [f"{'xyz'[k]} 轴 {rot_deg[k]:.0f}°" for k in range(3) if rot_deg[k] < MIN_ROTATION_DEG]
    accel_fail = max_ang_accel < MIN_ANG_ACCEL
    problems = []
    if rot_fail:
        problems.append({"check": "旋转覆盖（M105）",
                         "detail": f"累计转角不足 {MIN_ROTATION_DEG:.0f}°：" + "、".join(rot_fail)})
    if accel_fail:
        problems.append({"check": "角加速度（M107）",
                         "detail": f"最大角加速度 {max_ang_accel:.2f} rad/s² < {MIN_ANG_ACCEL}"})

    if problems:
        summary.fail("INSUFFICIENT_EXCITATION",
                     "；".join(p["detail"] for p in problems) + "。",
                     "重新采集：各轴向充分翻滚旋转（每轴累计 ≥45°），并加入快速启停的转腕动作"
                     "提供角加速度激励（M107）；深度（远近）变化是否充分请看「标定板覆盖」。")
        summary.links.append({"point_id": "board_coverage", "hint": "标定板覆盖"})
    else:
        summary.message = (f"三轴累计转角均 ≥{MIN_ROTATION_DEG:.0f}°，"
                           f"角加速度峰值 {max_ang_accel:.2f} rad/s² ≥{MIN_ANG_ACCEL}，"
                           "旋转与角加速度激励满足标定可观性要求。")

    summary.stats = {
        "capture": cap.path.name,
        "duration_s": round(duration_s, 2),
        "rotation_deg_xyz": [round(r, 1) for r in rot_deg],
        "max_ang_accel": round(max_ang_accel, 3),
    }

    # 累计转角曲线（每 200ms 一个采样点）
    step = max(1, len(samples) // 200)
    cum = [[0.0] * 3]
    for prev, cur in zip(samples, samples[1:]):
        dt = (cur[0] - prev[0]) / 1e9
        last = cum[-1]
        if 0 < dt <= 0.5:
            cum.append([last[k] + abs((prev[k + 1] + cur[k + 1]) / 2 - bias[k]) * dt * 180 / math.pi
                        for k in range(3)])
        else:
            cum.append(list(last))
    series = [("xyz"[k], [cum[i][k] for i in range(0, len(cum), step)], color)
              for k, color in enumerate(["#c62828", "#1565c0", "#2e7d32"])]
    sections = [
        "<div class='card'><h2>激励指标</h2>" + data_table([
            {"轴": "xyz"[k], "累计转角 °": f"{rot_deg[k]:.1f}",
             "门槛 °": f"≥{MIN_ROTATION_DEG:.0f}",
             "判定": "FAIL" if rot_deg[k] < MIN_ROTATION_DEG else "PASS"}
            for k in range(3)] + [
            {"轴": "角加速度峰值", "累计转角 °": f"{max_ang_accel:.2f} rad/s²",
             "门槛 °": f"≥{MIN_ANG_ACCEL}",
             "判定": "FAIL" if accel_fail else "PASS"}]) +
        kv_table([("采集时长", f"{duration_s:.1f} s"), ("陀螺样本数", len(samples))]) + "</div>",
        "<div class='card'><h2>累计转角曲线（°）</h2>" + svg_chart(series) +
        "<p>理想采集应三条曲线持续爬升；某轴曲线长时间水平 = 该轴缺旋转激励（M105）。</p></div>",
    ]
    summary.write(args.output)
    render_report("运动激励充分性", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
