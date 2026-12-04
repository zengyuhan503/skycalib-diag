#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AEC / 曝光健康：AEC 收敛、曝光异常帧、iso 顶格。

判定逻辑：
  - AEC 收敛：从采集开始到曝光进入稳态（稳态 = 后段中位数 ±10% 且连续 5 帧不越出）
    所需的帧数/时间；收敛帧数 >10 → WARN（启动段曝光未稳，板检测易失败）
  - 曝光异常帧：相对该路稳态中位数偏离 >±100%（<0.5× 或 >2×）的帧集合；
    异常帧占比 >5% → FAIL（AEC 失稳），>0 → WARN
  - iso 顶格：iso_gain 达到观测最大值的比例 >20% → WARN（疑似弱光/增益顶格）

退出码: 0=PASS/WARN, 1=FAIL, 2=数据不足/ERROR
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, render_report, svg_chart

OUTLIER_RATIO = 2.0      # 偏离稳态中位数 ±100%
OUTLIER_FAIL_FRAC = 0.05
SETTLE_BAND = 0.10       # 稳态带 ±10%
SETTLE_RUN = 5           # 连续 N 帧在带内视为进入稳态
SETTLE_WARN_FRAMES = 10
ISO_TOP_FRAC_WARN = 0.20


def analyze(frames):
    exp = [f.exposure_ns for f in frames]
    iso = [f.iso_gain for f in frames]
    ts = [f.timestamp for f in frames]
    n = len(exp)
    if n < 20:
        return None

    # 稳态基准：后 20% 帧的中位数（避开启动段）
    steady_exp = statistics.median(exp[int(n * 0.8):]) or 1

    # AEC 收敛：从头找首个连续 SETTLE_RUN 帧都在 ±10% 带内的起点
    lo, hi = steady_exp * (1 - SETTLE_BAND), steady_exp * (1 + SETTLE_BAND)
    settle_idx = None
    run = 0
    for i, e in enumerate(exp):
        run = run + 1 if lo <= e <= hi else 0
        if run >= SETTLE_RUN:
            settle_idx = i - SETTLE_RUN + 1
            break
    settle_frames = settle_idx if settle_idx is not None else n
    settle_ms = (ts[settle_idx] - ts[0]) / 1e6 if settle_idx is not None else None

    # 异常帧（相对稳态中位数）：跳过启动段（AEC 收敛窗口内的帧属收敛过程，非异常）
    lo2, hi2 = steady_exp / OUTLIER_RATIO, steady_exp * OUTLIER_RATIO
    skip = max(settle_frames, n // 20)
    outliers = [
        {"idx": i, "timestamp": ts[i], "exposure_ns": exp[i], "iso": iso[i],
         "dev": f"{exp[i] / steady_exp:.2f}×"}
        for i in range(skip, n) if exp[i] < lo2 or exp[i] > hi2
    ]

    # iso 顶格（观测最大值比例）
    iso_max = max(iso) if iso else 0
    iso_top = sum(1 for v in iso if iso_max and v >= iso_max) / n

    return {
        "frames": n,
        "steady_exp_ms": round(steady_exp / 1e6, 2),
        "settle_frames": settle_frames,
        "settle_ms": round(settle_ms, 0) if settle_ms is not None else None,
        "outliers": outliers,
        "iso_max": iso_max,
        "iso_top_frac": round(iso_top, 3),
        "exp_ms_series": [round(e / 1e6, 2) for e in exp],
        "iso_series": iso,
    }


def main():
    parser = base_parser("exposure_health", __doc__)
    args = parser.parse_args()

    summary = Summary(point_id="exposure_health")
    caps = ds.discover_captures(args.dataset)
    if not caps:
        summary.error("DATASET_NOT_FOUND", "未找到采集数据")
        summary.write(args.output)
        render_report("AEC / 曝光健康", summary, [], args.output)
        return summary.exit_code

    rows, problems, charts = [], [], []
    for cap in caps:
        groups = {}
        for s in cap.streams.values():
            groups.setdefault(s.cam_dir, []).append(s)
        for cam_dir, streams in sorted(groups.items(), key=lambda kv: kv[0].name):
            r = analyze(streams[0].frames)
            if r is None:
                continue
            r["capture"] = cap.path.name
            r["cam_dir"] = cam_dir.name
            r["cameras"] = ",".join(s.name for s in streams)
            rows.append(r)
            charts.append((f"{cam_dir.name} 曝光", r["exp_ms_series"], "#2563eb"))
            charts.append((f"{cam_dir.name} iso", r["iso_series"], "#d97706"))
            for o in r["outliers"]:
                problems.append({
                    "capture": cap.path.name, "cam": cam_dir.name, "check": "曝光异常帧",
                    "detail": f"帧{o['idx']} ts={o['timestamp']} 曝光 {o['exposure_ns'] / 1e6:.2f}ms"
                              f"（稳态 {o['dev']}）iso={o['iso']}",
                    "severity": "WARN",
                })
            frac = len(r["outliers"]) / r["frames"]
            if frac > OUTLIER_FAIL_FRAC:
                problems.append({
                    "capture": cap.path.name, "cam": cam_dir.name, "check": "AEC失稳",
                    "detail": f"{len(r['outliers'])}/{r['frames']}（{frac * 100:.1f}%）帧曝光异常",
                    "severity": "FAIL",
                })
            if r["settle_frames"] > SETTLE_WARN_FRAMES:
                problems.append({
                    "capture": cap.path.name, "cam": cam_dir.name, "check": "AEC收敛慢",
                    "detail": f"启动 {r['settle_frames']} 帧（{r['settle_ms']}ms）后曝光才进入稳态",
                    "severity": "WARN",
                })
            if r["iso_top_frac"] > ISO_TOP_FRAC_WARN:
                problems.append({
                    "capture": cap.path.name, "cam": cam_dir.name, "check": "iso顶格",
                    "detail": f"{r['iso_top_frac'] * 100:.0f}% 帧 iso_gain={r['iso_max']}（观测最大值）",
                    "severity": "WARN",
                })

    fails = [p for p in problems if p["severity"] == "FAIL"]
    warns = [p for p in problems if p["severity"] == "WARN"]
    if fails:
        summary.fail("AEC_UNSTABLE",
                     "；".join(f"{p['capture']} {p['cam']}：{p['detail']}" for p in fails),
                     "AEC 失稳会导致曝光不可控、板检测大面积失败；检查光照环境与采集器 AEC 配置。")
    elif warns:
        kind_code = {"曝光异常帧": "EXPOSURE_OUTLIER_FRAMES",
                     "AEC收敛慢": "AEC_SLOW_SETTLE", "iso顶格": "ISO_TOPPED"}
        kinds = sorted({p["check"] for p in warns})
        reasons = sorted({kind_code[k] for k in kinds})
        summary.warn("+".join(reasons),
                     f"{len(warns)} 项警告：" + "；".join(kinds),
                     "启动段曝光不稳的帧不参与极线判定即可；iso 长期顶格建议改善采集光照。")
    summary.stats = {"cameras": len(rows), "fail": len(fails), "warn": len(warns)}
    summary.problems = problems

    sections = [
        "<div class='card'><h2>各路相机概览</h2>" + data_table([
            {"采集": r["capture"], "目录": r["cam_dir"], "相机": r["cameras"],
             "帧数": r["frames"], "稳态曝光 ms": r["steady_exp_ms"],
             "AEC 收敛帧数": r["settle_frames"], "收敛耗时 ms": r["settle_ms"],
             "异常帧": len(r["outliers"]), "iso 最大值": r["iso_max"],
             "iso 顶格占比": f"{r['iso_top_frac'] * 100:.1f}%"}
            for r in rows
        ]) + "</div>",
        "<div class='card'><h2>逐帧曝光与 iso</h2>"
        + svg_chart(charts, x_label="帧序号")
        + "</div>",
        "<div class='card'><h2>问题集合</h2>" + data_table(problems) + "</div>",
    ]
    summary.write(args.output)
    render_report("AEC / 曝光健康", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
