#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IMU 时序健康：采样断层、相机-IMU 时钟域重叠、开头静止段。

判定规则与 e2c_convert/preflight.py 对齐（转换器同源）：
  - accel/gyro 相邻样本间隔 > 500ms → 断层（FAIL）；mag 断层只告警（磁力计非关键）
  - 相机与 IMU 时间范围无重叠 → 时钟域不一致（FAIL，预判 M100/M112）
  - 开头 4s 陀螺静止段：|ω|>0.1 rad/s 的样本占比 >5% → 非静止开头（FAIL）
    （XRCalib 需要静止前缀估计重力方向初值）

退出码: 0=PASS/WARN, 1=FAIL, 2=数据不足/ERROR
"""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, kv_table, render_report, svg_chart

GAP_LIMIT_NS = 500_000_000   # >500ms 断层
STILL_WINDOW_S = 4.0
GYRO_MOVE_THRESHOLD = 0.1    # rad/s
MOVE_FRACTION_LIMIT = 0.05


def analyze_sensor(ss: ds.SensorStream):
    ts = [s[0] for s in ss.samples]
    deltas = [b - a for a, b in zip(ts, ts[1:])]
    gaps = [(a, b, d) for a, b, d in zip(ts, ts[1:], deltas) if d > GAP_LIMIT_NS]
    med_ns = statistics.median(deltas) if deltas else 0
    return {
        "kind": ss.kind,
        "samples": len(ts),
        "rate_hz": round(1e9 / med_ns, 1) if med_ns else None,
        "median_dt_ms": round(med_ns / 1e6, 2) if med_ns else None,
        "range": (ts[0], ts[-1]) if ts else None,
        "gaps": gaps,
    }


def main():
    parser = base_parser("imu_timing", __doc__)
    args = parser.parse_args()

    summary = Summary(point_id="imu_timing")
    caps = ds.discover_captures(args.dataset)
    if not caps:
        summary.error("DATASET_NOT_FOUND", "未找到采集数据")
        summary.write(args.output)
        render_report("IMU 时序健康", summary, [], args.output)
        return summary.exit_code

    rows, problems, charts = [], [], []
    for cap in caps:
        cam_min = cam_max = None
        for s in cap.streams.values():
            ts = [f.timestamp for f in s.frames]
            if ts:
                cam_min = ts[0] if cam_min is None else min(cam_min, ts[0])
                cam_max = ts[-1] if cam_max is None else max(cam_max, ts[-1])

        sensors = {}
        for key, ss in cap.sensors.items():
            row = analyze_sensor(ss)
            row["capture"] = cap.path.name
            sensors[key] = row
            rows.append(row)
            for a, b, d in row["gaps"]:
                problems.append({
                    "capture": cap.path.name, "sensor": key, "check": "采样断层",
                    "detail": f"{a} → {b}，间隔 {d / 1e6:.0f} ms",
                    "severity": "FAIL" if row["kind"] in ("accelerometer", "gyroscope") else "WARN",
                })

            # 时钟域重叠
            if cam_min is not None and row["range"]:
                overlap_s = (min(cam_max, row["range"][1]) - max(cam_min, row["range"][0])) / 1e9
                row["overlap_s"] = round(max(overlap_s, 0), 1)
                if overlap_s <= 0:
                    problems.append({
                        "capture": cap.path.name, "sensor": key, "check": "时钟域重叠",
                        "detail": f"相机 [{cam_min},{cam_max}] 与 {key} [{row['range'][0]},{row['range'][1]}] 无重叠",
                        "severity": "FAIL",
                    })

        # 开头静止段（陀螺）
        gyro = cap.sensors.get("gyroscope_0") or next(
            (ss for k, ss in cap.sensors.items() if ss.kind == "gyroscope"), None)
        if gyro and len(gyro.samples) > 10:
            t0 = gyro.samples[0][0]
            win = [s for s in gyro.samples if s[0] <= t0 + int(STILL_WINDOW_S * 1e9)]
            if len(win) >= 10:
                omegas = [math.sqrt(s[1] ** 2 + s[2] ** 2 + s[3] ** 2) for s in win]
                moving = sum(1 for o in omegas if o > GYRO_MOVE_THRESHOLD)
                frac = moving / len(win)
                row_g = sensors.get("gyroscope_0") or rows[-1]
                row_g["still_frac"] = round(frac, 3)
                row_g["still_omega_max"] = round(max(omegas), 3)
                charts.append((f"{cap.path.name} 开头{STILL_WINDOW_S:.0f}s |ω|", omegas, "#2563eb"))
                if frac > MOVE_FRACTION_LIMIT:
                    problems.append({
                        "capture": cap.path.name, "sensor": "gyroscope_0", "check": "开头静止段",
                        "detail": f"{moving}/{len(win)}（{frac * 100:.0f}%）样本角速度 > "
                                  f"{GYRO_MOVE_THRESHOLD} rad/s，峰值 {max(omegas):.3f} rad/s",
                        "severity": "FAIL",
                    })

    fails = [p for p in problems if p["severity"] == "FAIL"]
    warns = [p for p in problems if p["severity"] == "WARN"]
    if fails:
        checks = sorted({p["check"] for p in fails})
        reason_map = {
            "采样断层": "IMU_TIMESTAMP_GAP",
            "时钟域重叠": "CLOCK_DOMAIN_MISMATCH",
            "开头静止段": "NON_STATIONARY_START",
        }
        reasons = sorted({reason_map[p["check"]] for p in fails})
        sugg_map = {
            "IMU_TIMESTAMP_GAP": "IMU 数据断层会破坏标定的时间连续性，检查采集器/驱动后重新采集",
            "CLOCK_DOMAIN_MISMATCH": "相机与 IMU 时钟域不一致（预判 M100/M112），检查设备时间同步配置",
            "NON_STATIONARY_START": "采集开头需保持设备完全静止 ≥4s 再运动（XRCalib 需要静止前缀估计重力方向）",
        }
        summary.fail(
            "+".join(reasons),
            "；".join(sorted({f"{p['capture']} {p['check']}：{p['detail']}" for p in fails})),
            "；".join(sorted({sugg_map[r] for r in reasons})),
        )
    elif warns:
        summary.warn("MAG_TIMESTAMP_GAP",
                     f"磁力计采样断层 {len(warns)} 处（非关键传感器，仅告警）",
                     "一般不影响标定；如伴随 accel/gyro 异常需一并检查。")
    summary.stats = {"captures": len(caps), "sensors": len(rows),
                     "fail": len(fails), "warn": len(warns)}
    summary.problems = problems

    sections = [
        "<div class='card'><h2>传感器概览</h2>" + data_table([
            {"采集": r["capture"], "传感器": r["kind"], "样本数": r["samples"],
             "采样率 Hz": r["rate_hz"], "间隔中位 ms": r["median_dt_ms"],
             "断层（>500ms）": len(r["gaps"]),
             "与相机重叠 s": r.get("overlap_s", "—"),
             "开头静止段移动占比": (f"{r['still_frac'] * 100:.1f}%" if "still_frac" in r else "—")}
            for r in rows
        ]) + f"<p>判定规则：accel/gyro 断层 >{GAP_LIMIT_NS / 1e6:.0f}ms 为 FAIL；mag 仅告警；"
        f"开头静止段要求 |ω|≤{GYRO_MOVE_THRESHOLD} rad/s 的样本占比 ≥{100 - MOVE_FRACTION_LIMIT * 100:.0f}%。</p></div>",
    ]
    if charts:
        sections.append(
            "<div class='card'><h2>开头静止段角速度 |ω|（rad/s）</h2>"
            + svg_chart(charts, x_label="样本序号（开头 4s 窗口）", y_label="rad/s",
                        hlines=[(GYRO_MOVE_THRESHOLD, "#dc2626", f"移动阈值 {GYRO_MOVE_THRESHOLD} rad/s")])
            + "<p>超过红线即视为运动样本；>5% 样本越线判定为非静止开头。</p></div>")
    sections.append("<div class='card'><h2>问题集合</h2>" + data_table(problems) + "</div>")
    summary.write(args.output)
    render_report("IMU 时序健康", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
