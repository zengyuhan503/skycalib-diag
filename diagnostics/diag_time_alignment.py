#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全相机时间对齐矩阵：两两相位差、漂移趋势、可配对率、offset 建议。

正确性要点：
  - 相位差 = A 帧时间戳到 B 最近帧时间戳的最小偏差（bisect 最近邻），不是帧序号差。
  - 稳定段统计：剔除前 5% 帧（采集器启动瞬态），用中位数抗离群。
  - 漂移判定：按时间分 10 段取各段中位数，漂移幅度 = max(段中位) - min(段中位)。
    恒定偏移（漂移幅度小）→ 时钟基准偏移，offset 补偿有效；
    漂移 → 时钟漂移或真实异步，offset 救不了运动帧，需 RGB 同步根因判定。
  - 打包流（trackingA+B 同 MetaInfo）共享时间轴，矩阵按 MetaInfo 去重。

退出码: 0=PASS/WARN, 1=FAIL, 2=INSUFFICIENT_DATA/ERROR
"""
import bisect
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, kv_table, render_report, svg_chart

DRIFT_LIMIT_MS = 2.0     # 漂移幅度超过此值判定为漂移（非恒定偏移）
PAIR_RATE_MIN = 0.90     # 可配对率门槛
SEGMENTS = 10


def phase_series(ts_a, ts_b):
    """A 每帧到 B 最近帧的偏差 ms 序列。"""
    gaps = []
    for t in ts_a:
        i = bisect.bisect_left(ts_b, t)
        cands = [ts_b[j] - t for j in (i - 1, i) if 0 <= j < len(ts_b)]
        gaps.append(min(cands, key=abs) / 1e6)
    return gaps


def segment_medians(series, k=SEGMENTS):
    n = len(series)
    return [statistics.median(series[i * n // k:(i + 1) * n // k]) for i in range(k)]


def analyze_pair(name_a, ts_a, name_b, ts_b, tolerance_ms):
    gaps = phase_series(ts_a, ts_b)
    n = len(gaps)
    stable = gaps[n // 20:] if n > 20 else gaps
    med = statistics.median(stable) if stable else 0.0
    paired = sum(1 for g in gaps if abs(g) <= tolerance_ms)
    rate = paired / n if n else 0.0

    # 帧率不同的对：最近邻相位差随时钟节拍周期性摆动，相位判定无意义 → N/A
    med_int_a = statistics.median([b - a for a, b in zip(ts_a, ts_a[1:])]) if len(ts_a) > 1 else 0
    med_int_b = statistics.median([b - a for a, b in zip(ts_b, ts_b[1:])]) if len(ts_b) > 1 else 0
    if med_int_a and med_int_b and abs(med_int_a - med_int_b) / max(med_int_a, med_int_b) > 0.2:
        return {"a": name_a, "b": name_b, "frames_a": len(ts_a), "frames_b": len(ts_b),
                "paired": paired, "rate": rate, "median_ms": med,
                "min_ms": None, "max_ms": None, "drift_ms": None, "seg_medians": None,
                "reason": None, "verdict": "N/A", "suggested_offset_ms": None, "gaps": gaps,
                "note": f"帧率不同（{med_int_a/1e6:.1f}ms vs {med_int_b/1e6:.1f}ms），相位差不可比"}

    segs = segment_medians(gaps) if n >= SEGMENTS * 2 else [med]
    drift = max(segs) - min(segs)

    if rate >= PAIR_RATE_MIN:
        reason, verdict = None, "PASS"
    elif drift <= DRIFT_LIMIT_MS:
        reason, verdict = "TIMESTAMP_OFFSET_STABLE", "FAIL"
    else:
        reason, verdict = "TIMESTAMP_DRIFT", "FAIL"

    return {
        "a": name_a, "b": name_b,
        "frames_a": len(ts_a), "frames_b": len(ts_b),
        "paired": paired, "rate": rate,
        "median_ms": med, "min_ms": min(stable) if stable else None,
        "max_ms": max(stable) if stable else None,
        "drift_ms": drift, "seg_medians": segs,
        "reason": reason, "verdict": verdict,
        "suggested_offset_ms": round(-med, 3) if reason == "TIMESTAMP_OFFSET_STABLE" else None,
        "gaps": gaps, "note": "",
    }


def main():
    parser = base_parser("time_alignment", __doc__)
    parser.add_argument("--tolerance-ms", type=float, default=1.0,
                        help="帧配对容差（与极线检查 max_time_gap_ms 对齐）")
    args = parser.parse_args()

    summary = Summary(point_id="time_alignment")
    caps = ds.discover_captures(args.dataset)
    if not caps:
        summary.error("DATASET_NOT_FOUND", "未找到采集数据（Camera*/MetaInfo.xml）")
        summary.write(args.output)
        render_report("全相机时间对齐矩阵", summary, [], args.output)
        return summary.exit_code

    all_pair_rows, problems, links = [], [], []
    worst = None
    for cap in caps:
        # 按 MetaInfo 去重（打包流共享时间轴）
        timelines = {}
        labels = {}
        for s in cap.streams.values():
            key = str(s.meta)
            timelines.setdefault(key, [f.timestamp for f in s.frames])
            labels.setdefault(key, []).append(s.name)
        keys = list(timelines)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                names_a, names_b = labels[keys[i]], labels[keys[j]]
                row = analyze_pair("+".join(names_a), timelines[keys[i]],
                                   "+".join(names_b), timelines[keys[j]],
                                   args.tolerance_ms)
                row["capture"] = cap.path.name
                row.pop("gaps")  # 明细只保留最差的一对，避免结果过大
                all_pair_rows.append(row)
                if row["verdict"] == "FAIL":
                    problems.append({
                        "capture": cap.path.name,
                        "pair": f"{row['a']} ↔ {row['b']}",
                        "phase_median_ms": round(abs(row["median_ms"]), 2),
                        "drift_ms": round(row["drift_ms"], 2),
                        "paired_rate": f"{row['rate'] * 100:.1f}%",
                        "reason": row["reason"],
                        "suggested_offset_ms": row["suggested_offset_ms"],
                        "offset_target": row["b"],
                    })
                    if worst is None or abs(row["median_ms"]) > abs(worst["median_ms"]):
                        worst = {**row, "gaps": phase_series(timelines[keys[i]], timelines[keys[j]]),
                                 "capture": cap.path.name}

    fails = [p for p in problems]
    if fails:
        stable_off = [p for p in fails if p["reason"] == "TIMESTAMP_OFFSET_STABLE"]
        drifts = [p for p in fails if p["reason"] == "TIMESTAMP_DRIFT"]
        msgs, suggs = [], []
        if stable_off:
            off = max(stable_off, key=lambda p: p["phase_median_ms"])
            msgs.append(f"{off['pair']} 恒定偏移 {off['phase_median_ms']}ms（漂移 {off['drift_ms']:.2f}ms），"
                        f"可配对率 {off['paired_rate']}")
            # 归属显式：offset 作用于相位差为负的一侧（B 偏早 → 对 B 加正偏移）
            target = off["offset_target"]
            low = target.lower()
            param = ("left_offset_ms" if "left" in low
                     else "right_offset_ms" if "right" in low else "offset_ms")
            suggs.append(f"属时钟基准偏移：{target} 时间轴偏早 {off['phase_median_ms']}ms，"
                         f"对 {target} 配置 {param}={off['suggested_offset_ms']} 后复跑极线检查")
            links.append({"point_id": "epipolar",
                          "hint": f"带 {param}={off['suggested_offset_ms']} 复跑极线检查"})
        if drifts:
            d = max(drifts, key=lambda p: p["drift_ms"])
            msgs.append(f"{d['pair']} 相位差漂移 {d['drift_ms']:.2f}ms，offset 无法补偿运动帧")
            suggs.append("跑「RGB 同步根因判定」区分时钟漂移与真实曝光异步，疑似硬件/固件问题")
            links.append({"point_id": "rgb_sync", "hint": "RGB 同步根因判定"})
        reason = "+".join(sorted({p["reason"] for p in fails}))
        summary.fail(reason, "；".join(msgs), "；".join(suggs))
    summary.links = links
    summary.stats = {
        "captures": len(caps), "pairs": len(all_pair_rows), "fail_pairs": len(fails),
        "worst_phase_ms": round(abs(worst["median_ms"]), 3) if worst else None,
        "suggested_offset_ms": worst["suggested_offset_ms"] if worst else None,
    }
    summary.problems = problems

    sections = [
        "<div class='card'><h2>两两相位差矩阵（按 MetaInfo 时间轴）</h2>" + data_table([
            {"采集": r["capture"], "A": r["a"], "B": r["b"],
             "帧数 A/B": f"{r['frames_a']}/{r['frames_b']}",
             "相位差中位 ms": (round(abs(r["median_ms"]), 2) if r["verdict"] != "N/A" else "—"),
             "漂移 ms": (round(r["drift_ms"], 2) if r["drift_ms"] is not None else "—"),
             "可配对率": f"{r['rate'] * 100:.1f}%",
             "判定": r["verdict"],
             "备注": r["note"] or (f"offset 建议 {r['suggested_offset_ms']}ms"
                                   if r["suggested_offset_ms"] is not None else "—")}
            for r in all_pair_rows
        ]) + "<p>打包流（trackingA+B、ctrl-trackingA+B）共享同一 MetaInfo 时间轴，天然同相；"
        "帧率不同的相机对不做相位判定（标记 N/A）。</p></div>",
    ]
    if worst:
        segs = worst["seg_medians"]
        sections += [
            f"<div class='card'><h2>最差相机对：{worst['a']} ↔ {worst['b']}（{worst['capture']}）</h2>"
            + kv_table([
                ("相位差中位（B-A）", f"{worst['median_ms']:.2f} ms（绝对值 {abs(worst['median_ms']):.2f}）"),
                ("漂移幅度", f"{worst['drift_ms']:.2f} ms（阈值 {DRIFT_LIMIT_MS}ms）"),
                ("可配对率", f"{worst['rate'] * 100:.1f}%（{worst['paired']}/{worst['frames_a']}）"),
                ("建议 offset", (f"对 {worst['b']} 加 {worst['suggested_offset_ms']} ms"
                                if worst["suggested_offset_ms"] is not None else "漂移不可配 offset")),
            ])
            + "<h3>逐帧相位差（ms）</h3>"
            + svg_chart([("相位差", worst["gaps"], "#1675ad")], x_label="帧序号", y_label="ms",
                        hlines=[(args.tolerance_ms, "#c62828", f"配对阈值 {args.tolerance_ms}ms")])
            + "<h3>分段中位漂移</h3>"
            + svg_chart([("段中位", segs, "#b8860b")], x_label=f"时间分段（{SEGMENTS} 段）", y_label="ms")
            + "</div>",
        ]
    sections.append(
        "<div class='card'><h2>问题集合</h2>" + data_table(problems) + "</div>"
        "<details class='card'><summary>判定逻辑说明</summary><pre class='mono'>"
        f"相位差：A 帧时间戳 → B 最近帧偏差（bisect 最近邻）；稳定段剔除前 5% 启动瞬态。\n"
        f"漂移：按时间分 {SEGMENTS} 段取段中位，漂移幅度 = max - min；>{DRIFT_LIMIT_MS}ms 判定漂移。\n"
        f"可配对率 ≥ {PAIR_RATE_MIN:.0%} → PASS；恒定偏移 → TIMESTAMP_OFFSET_STABLE（可配 offset）；漂移 → TIMESTAMP_DRIFT（需 rgb_sync 进一步判定）。\n"
        "offset 建议 = -median(稳定段相位差)，仅对恒定偏移有效，不能补偿漂移。</pre></details>")
    summary.write(args.output)
    render_report("全相机时间对齐矩阵", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
