#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IMU 静态偏置与噪声：利用开头静止段直接实测 accel/gyro 零偏与噪声。

原理：
  - 陀螺仪静止时输出即零偏（逐轴均值），超 ±0.06 rad/s 即硬件异常（M14）。
  - 加速度计静止时输出为重力，||a|| - 9.81 的偏差给出零偏量级初筛（M13/M103）。
    注意：逐轴 aBias 需要已知姿态，静态观测只能做 ||a|| 偏差与逐轴分布初筛，
    精确值以标定求解的 aBias（见「标定结果复核」）为准。
  - 开头未静止（|ω|>0.1 rad/s 样本占比 >5%）时本诊断点给出 INSUFFICIENT_DATA，
    先看「IMU 时序健康」的非静止开头问题（P15）。

退出码: 0=PASS, 1=FAIL, 2=INSUFFICIENT_DATA/ERROR
"""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, kv_table, render_report

GYRO_BIAS_MAX = 0.06      # rad/s（与 parse_calib THRESHOLDS.gyro_bias_max 对齐）
ACCEL_NORM_TOL = 0.6      # m/s²（与 accel_bias_max 对齐的初筛阈值）
STATIC_WINDOW_S = 4.0     # 开头静止窗口（与 P15 一致）
MOVE_THRESHOLD = 0.1      # rad/s，静止判定
G = 9.80665


def main():
    parser = base_parser("imu_static_bias", __doc__)
    parser.add_argument("--capture", default=None, help="多会话数据集时指定采集目录名")
    args = parser.parse_args()
    summary = Summary(point_id="imu_static_bias")

    caps = ds.discover_captures(args.dataset)
    cap = next((c for c in caps if not args.capture or c.path.name == args.capture), None)
    if cap is None or "gyroscope_0" not in cap.sensors or "accelerometer_0" not in cap.sensors:
        summary.error("IMU_DATA_MISSING", "未找到 accel/gyro 传感器数据（P12：检查数据集 Sensors/ 目录）")
        summary.write(args.output)
        render_report("IMU 静态偏置与噪声", summary, [], args.output)
        return summary.exit_code

    gyro = cap.sensors["gyroscope_0"].samples
    accel = cap.sensors["accelerometer_0"].samples
    if len(gyro) < 50 or len(accel) < 50:
        summary.error("IMU_DATA_MISSING", f"IMU 样本过少（gyro {len(gyro)} / accel {len(accel)}）")
        summary.write(args.output)
        render_report("IMU 静态偏置与噪声", summary, [], args.output)
        return summary.exit_code

    # 开头静止窗口（gyro 时间基准）
    t0 = gyro[0][0]
    win_end = t0 + STATIC_WINDOW_S * 1e9
    g_win = [s for s in gyro if s[0] <= win_end]
    move_frac = sum(1 for s in g_win
                    if math.sqrt(s[1] ** 2 + s[2] ** 2 + s[3] ** 2) > MOVE_THRESHOLD) / len(g_win)
    if move_frac > 0.05:
        summary.insufficient(
            "NON_STATIONARY_START",
            f"开头 {STATIC_WINDOW_S:.0f}s 窗口内 |ω|>{MOVE_THRESHOLD} rad/s 的样本占 {move_frac * 100:.1f}%，"
            "非静止段无法实测零偏（P15：采集开头需保持静止 ≥4s）。",
            "先跑「IMU 时序健康」确认开头静止段；重新采集时保持设备静止 ≥4s 后再测本项。")
        summary.links.append({"point_id": "imu_timing", "hint": "IMU 时序健康"})
        summary.stats = {"move_fraction": round(move_frac, 4)}
        summary.write(args.output)
        render_report("IMU 静态偏置与噪声", summary, [], args.output)
        return summary.exit_code

    # 陀螺零偏：静止窗口逐轴均值/标准差
    g_stats = []
    gyro_fail = []
    for i, axis in enumerate("xyz", start=1):
        vals = [s[i] for s in g_win]
        mean, std = statistics.fmean(vals), statistics.pstdev(vals)
        g_stats.append((axis, mean, std))
        if abs(mean) > GYRO_BIAS_MAX:
            gyro_fail.append(f"{axis} 轴 {mean:+.4f} rad/s")

    # 加速度计：同一窗口（按时间戳截取）
    a_win = [s for s in accel if t0 <= s[0] <= win_end] or accel[:50]
    a_stats = []
    for i, axis in enumerate("xyz", start=1):
        vals = [s[i] for s in a_win]
        a_stats.append((axis, statistics.fmean(vals), statistics.pstdev(vals)))
    norms = [math.sqrt(s[1] ** 2 + s[2] ** 2 + s[3] ** 2) for s in a_win]
    norm_mean = statistics.fmean(norms)
    norm_dev = norm_mean - G
    accel_fail = abs(norm_dev) > ACCEL_NORM_TOL

    problems = []
    if gyro_fail:
        problems.append({"check": "陀螺零偏（M14）", "detail": "；".join(gyro_fail)})
    if accel_fail:
        problems.append({"check": "加速度计模长偏差（M13/M103）",
                         "detail": f"||a||={norm_mean:.4f} m/s²，偏离 g {norm_dev:+.4f} m/s²"})

    if problems:
        summary.fail("IMU_STATIC_BIAS_EXCEEDED",
                     "静止段实测零偏超阈值：" + "；".join(p["detail"] for p in problems) +
                     "。静止段测量排除了运动干扰，超阈值基本指向 IMU 硬件。",
                     "陀螺/加速度计零偏是硬件属性，重标通常无法消除，建议按 M13/M14 送修；"
                     "可用「标定结果复核」查看标定求解的 aBias/wBias 精确值交叉确认。")
    else:
        summary.message = (f"静止窗口 {len(g_win)} 个陀螺样本、{len(a_win)} 个加速度样本："
                           "各轴陀螺零偏 ≤0.06 rad/s，加速度模长与 g 偏差 ≤0.6 m/s²，未见硬件零偏异常。")

    summary.stats = {
        "capture": cap.path.name,
        "static_window_s": STATIC_WINDOW_S,
        "gyro_bias_xyz": [round(m, 5) for _, m, _ in g_stats],
        "gyro_std_xyz": [round(s, 5) for _, _, s in g_stats],
        "accel_norm_mean": round(norm_mean, 4),
        "accel_norm_dev": round(norm_dev, 4),
    }

    sections = [
        "<div class='card'><h2>静止窗口</h2>" + kv_table([
            ("采集会话", cap.path.name),
            ("窗口", f"开头 {STATIC_WINDOW_S:.0f}s（|ω|>{MOVE_THRESHOLD} 样本占 {move_frac * 100:.1f}%）"),
            ("样本数", f"gyro {len(g_win)} / accel {len(a_win)}"),
        ]) + "</div>",
        "<div class='card'><h2>陀螺仪：静止零偏与噪声</h2>" + data_table([
            {"轴": ax, "零偏（均值）rad/s": f"{m:+.5f}", "噪声（标准差）rad/s": f"{s:.5f}",
             "判定": "FAIL" if abs(m) > GYRO_BIAS_MAX else "PASS"}
            for ax, m, s in g_stats]) +
        f"<p>静止时陀螺输出即零偏，判定阈值 |bias| ≤ {GYRO_BIAS_MAX} rad/s（对应错误码 M14）。</p></div>",
        "<div class='card'><h2>加速度计：静态模长初筛</h2>" + data_table([
            {"轴": ax, "静态均值 m/s²": f"{m:+.4f}", "噪声（标准差）m/s²": f"{s:.4f}"}
            for ax, m, s in a_stats]) + kv_table([
            ("||a|| 均值", f"{norm_mean:.4f} m/s²"),
            ("与 g 偏差", f"{norm_dev:+.4f} m/s²（阈值 ±{ACCEL_NORM_TOL}，对应 M13/M103）"),
        ]) + "<p>逐轴 aBias 依赖姿态，静态模长偏差是初筛；精确逐轴值以标定求解为准（「标定结果复核」）。</p></div>",
    ]
    summary.write(args.output)
    render_report("IMU 静态偏置与噪声", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
