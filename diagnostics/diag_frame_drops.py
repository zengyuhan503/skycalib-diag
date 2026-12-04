#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""丢帧三层分析：时间戳断层 + nFrame 硬件帧序号跳号 + 文件数交叉。

正确性要点：
  - 间隔基准取该路相机的实际中位帧间隔（不硬编码 fps：RGB 约 7.5fps、tracking 约 15fps）。
  - nFrame 是传感器/采集器层帧计数器。每路的正常步进（步幅）取众数：
    RGB 传感器 30fps 按 1/4 抽帧 → 步幅 4；tracking 1/2 抽帧 → 步幅 2。
    不假设固定值，按众数自适应；nFrame 字段缺失（-1）时该层跳过并注明。
  - 三层交叉分类根因：
      时间戳断层 + nFrame 同步跳号  → SENSOR_OR_CAPTURE_DROP（传感器/采集器丢帧，时间轴真实断裂）
      仅时间戳断层                  → TIMESTAMP_GAP（logger/打时间戳异常，帧本身可能在）
      仅文件缺失                    → COPY_FRAME_LOSS（拉取/拷贝丢失）
      文件多于 MetaInfo             → ORPHAN_FILES（孤儿帧，警告级）

退出码: 0=PASS/WARN, 1=FAIL, 2=INSUFFICIENT_DATA/ERROR
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, kv_table, render_report, svg_chart

SEVERE_GAP_NS = 1_000_000_000  # >1s 视为严重断层


def median(vals):
    s = sorted(vals)
    n = len(s)
    if not n:
        return 0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def analyze_stream(cam_dir_name, stream_names, frames, files):
    """对一路 MetaInfo 时间轴做三层分析。返回 (layer_rows, deltas_ms)。"""
    ts = [f.timestamp for f in frames]
    deltas = [b - a for a, b in zip(ts, ts[1:])]
    deltas_ms = [d / 1e6 for d in deltas]
    med_ns = median(deltas) if deltas else 0

    # ── 第一层：时间戳断层 ──
    ts_gaps = []
    if med_ns > 0:
        for a, b, d in zip(ts, ts[1:], deltas):
            if d > med_ns * 1.5:
                lost = max(round(d / med_ns) - 1, 1)
                ts_gaps.append({"before_ts": a, "after_ts": b, "gap_ns": d, "lost_est": lost,
                                "severe": d > SEVERE_GAP_NS})

    # ── 第二层：nFrame 硬件帧序号 ──
    # 正确性：只有 delta > 步幅才是丢帧（序号跳号）；delta < 步幅常见于采集启动时
    # 序号从步幅中途开始对齐（后续全程恒偏移），属信息级异常，不算丢帧。
    nf_known = [f.nframe for f in frames if f.nframe >= 0]
    nf_gaps = []
    nf_early = []
    nf_stride = None
    nf_skipped = len(nf_known) != len(frames)
    if nf_known and not nf_skipped:
        nf_deltas = [b - a for a, b in zip(nf_known, nf_known[1:])]
        nf_stride = Counter(nf_deltas).most_common(1)[0][0]
        for idx, (a, b, d) in enumerate(zip(nf_known, nf_known[1:], nf_deltas)):
            if d > nf_stride:
                nf_gaps.append({"frame_idx": idx, "nframe_before": a, "nframe_after": b,
                                "delta": d, "stride": nf_stride})
            elif d < nf_stride:
                nf_early.append({"frame_idx": idx, "nframe_before": a, "nframe_after": b,
                                 "delta": d, "stride": nf_stride})

    # ── 第三层：文件 ↔ MetaInfo 交叉 ──
    meta_files = {f.filename for f in frames}
    missing = sorted(meta_files - files)
    orphan = sorted(f for f in files if f not in meta_files)

    # ── 根因分类 ──
    if ts_gaps and nf_gaps:
        reason, verdict = "SENSOR_OR_CAPTURE_DROP", "FAIL"
    elif ts_gaps:
        reason, verdict = "TIMESTAMP_GAP", "FAIL"
    elif missing:
        reason, verdict = "COPY_FRAME_LOSS", "FAIL"
    elif orphan:
        reason, verdict = "ORPHAN_FILES", "WARN"
    else:
        reason, verdict = None, "PASS"

    row = {
        "cam_dir": cam_dir_name, "cameras": ",".join(stream_names),
        "frames": len(frames), "files": len(files),
        "median_dt_ms": round(med_ns / 1e6, 2) if med_ns else None,
        "span_s": round((ts[-1] - ts[0]) / 1e9, 1) if len(ts) > 1 else 0,
        "ts_gaps": len(ts_gaps), "ts_lost_est": sum(g["lost_est"] for g in ts_gaps),
        "severe_gaps": sum(1 for g in ts_gaps if g["severe"]),
        "nf_stride": ("跳过(字段缺失)" if nf_skipped else nf_stride),
        "nf_gaps": len(nf_gaps), "nf_early": len(nf_early),
        "missing_files": len(missing), "orphan_files": len(orphan),
        "reason": reason, "verdict": verdict,
        "ts_gap_detail": ts_gaps, "nf_gap_detail": nf_gaps, "nf_early_detail": nf_early,
        "missing_detail": missing[:50], "orphan_detail": orphan[:50],
    }
    return row, deltas_ms


def main():
    parser = base_parser("frame_drops", __doc__)
    args = parser.parse_args()

    summary = Summary(point_id="frame_drops")
    caps = ds.discover_captures(args.dataset)
    if not caps:
        summary.error("DATASET_NOT_FOUND", "未找到采集数据（Camera*/MetaInfo.xml）")
        summary.write(args.output)
        render_report("丢帧三层分析", summary, [], args.output)
        return summary.exit_code

    rows, charts, problems = [], [], []
    for cap in caps:
        groups = {}
        for s in cap.streams.values():
            groups.setdefault(s.cam_dir, []).append(s)
        for cam_dir, streams in sorted(groups.items(), key=lambda kv: kv[0].name):
            files = {p.name for p in cam_dir.iterdir()
                     if p.suffix.lower() in ds.IMG_EXTS}
            row, deltas_ms = analyze_stream(
                cam_dir.name, [s.name for s in streams], streams[0].frames, files)
            row["capture"] = cap.path.name
            rows.append(row)
            charts.append((f"{cam_dir.name} 帧间隔", deltas_ms, "#1675ad"))
            for g in row["ts_gap_detail"]:
                problems.append({"capture": cap.path.name, "cam": cam_dir.name, "layer": "时间戳",
                                 "位置": f"{g['before_ts']} → {g['after_ts']}",
                                 "间隔 ms": round(g["gap_ns"] / 1e6, 1),
                                 "估算丢帧": g["lost_est"],
                                 "严重": "是(>1s)" if g["severe"] else "否"})
            for g in row["nf_gap_detail"]:
                problems.append({"capture": cap.path.name, "cam": cam_dir.name, "layer": "nFrame跳号",
                                 "位置": f"帧{g['frame_idx']}（{g['nframe_before']} → {g['nframe_after']}）",
                                 "间隔 ms": f"步进 {g['delta']}（正常 {g['stride']}）",
                                 "估算丢帧": max(round(g["delta"] / g["stride"]) - 1, 0), "严重": "—"})
            for g in row["nf_early_detail"]:
                problems.append({"capture": cap.path.name, "cam": cam_dir.name, "layer": "nFrame序号提前(信息)",
                                 "位置": f"帧{g['frame_idx']}（{g['nframe_before']} → {g['nframe_after']}）",
                                 "间隔 ms": f"步进 {g['delta']}（正常 {g['stride']}）",
                                 "估算丢帧": "—", "严重": "—"})
            for f in row["missing_detail"]:
                problems.append({"capture": cap.path.name, "cam": cam_dir.name, "layer": "文件缺失",
                                 "位置": f, "间隔 ms": "—", "估算丢帧": 1, "严重": "—"})
            for f in row["orphan_detail"]:
                problems.append({"capture": cap.path.name, "cam": cam_dir.name, "layer": "孤儿文件",
                                 "位置": f, "间隔 ms": "—", "估算丢帧": "—", "严重": "—"})

    fails = [r for r in rows if r["verdict"] == "FAIL"]
    warns = [r for r in rows if r["verdict"] == "WARN"]
    if fails:
        reasons = sorted({r["reason"] for r in fails})
        reason_cn = {
            "SENSOR_OR_CAPTURE_DROP": "传感器/采集器丢帧（时间戳断层与 nFrame 跳号同时出现，时间轴真实断裂）",
            "TIMESTAMP_GAP": "时间戳断层（nFrame 连续，疑似 logger/打时间戳异常）",
            "COPY_FRAME_LOSS": "文件缺失（MetaInfo 登记的图像不在磁盘，疑似拉取/拷贝丢失）",
        }
        summary.fail(
            "+".join(reasons),
            "；".join(f"{r['cam_dir']}({reason_cn.get(r['reason'], r['reason'])})"
                      for r in fails),
            "按根因分类处理：传感器丢帧需检查采集器与链路；拷贝丢失重新拉取数据集；"
            "孤儿帧通常无害，反复出现则检查采集端写盘。",
        )
    elif warns:
        summary.warn(
            "ORPHAN_FILES",
            "；".join(f"{r['cam_dir']} 孤儿文件 {r['orphan_files']} 个" for r in warns),
            "孤儿帧不参与时间配对，影响极小；如反复出现需检查采集端写盘逻辑。",
        )
    summary.stats = {"cameras": len(rows), "fail": len(fails), "warn": len(warns),
                     "ts_gaps_total": sum(r["ts_gaps"] for r in rows),
                     "nf_gaps_total": sum(r["nf_gaps"] for r in rows)}
    summary.problems = problems

    med_hline = [r["median_dt_ms"] * 1.5 for r in rows if r["median_dt_ms"]]
    sections = [
        "<div class='card'><h2>三层判定总览</h2>" + data_table([
            {"采集": r["capture"], "目录": r["cam_dir"], "相机": r["cameras"],
             "帧数": r["frames"], "文件数": r["files"],
             "间隔中位 ms": r["median_dt_ms"], "时长 s": r["span_s"],
             "时间戳断层": r["ts_gaps"], "nFrame 步幅": r["nf_stride"],
             "nFrame 跳号": r["nf_gaps"], "文件缺失": r["missing_files"],
             "孤儿文件": r["orphan_files"], "判定": r["verdict"]} for r in rows
        ]) + "</div>",
        "<div class='card'><h2>逐帧间隔曲线（ms）</h2>"
        + svg_chart(charts, x_label="帧序号", y_label="ms",
                    hlines=[(min(med_hline), "#c62828", f"断层阈值(最小路) {min(med_hline):.1f}ms")] if med_hline else [])
        + "<p>尖峰超过阈值线即断层。多路曲线同图叠加，横向可比对各路基准间隔差异。</p></div>",
        "<div class='card'><h2>问题集合（丢帧点/异常点明细）</h2>" + data_table(problems) + "</div>",
        "<details class='card'><summary>判定逻辑说明</summary><pre class='mono'>"
        "第一层 时间戳：相邻帧间隔 > 该路中位间隔 ×1.5 → 断层，估算丢帧 = round(间隔/中位) - 1；>1s 标记严重。\n"
        "第二层 nFrame：步幅取众数（RGB 传感器 30fps 抽帧后典型为 4，tracking 为 2）。\n"
        "  步进 > 步幅 → 跳号丢帧（估算丢帧 = round(步进/步幅) - 1）；\n"
        "  步进 < 步幅 → 序号提前，常见于启动对齐，信息级不计丢帧。\n"
        "第三层 文件：MetaInfo 登记但磁盘缺失 = 拷贝丢失；磁盘有但 MetaInfo 未登记 = 孤儿文件。\n"
        "根因分类：时间戳+nFrame 同时异常 → 传感器/采集器丢帧；仅时间戳 → 打时间戳异常；仅文件 → 拷贝丢失。</pre></details>",
    ]
    summary.write(args.output)
    render_report("丢帧三层分析", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
