#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用真实数据集 + common.report 渲染库生成报告设计图（同时验证渲染库）。"""
import bisect
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "diagnostics"))
from common import dataset as ds
from common.contract import Summary
from common.report import (data_table, kv_table, render_report, svg_chart)

DATASET = Path(r"J:/E6/极线检测/qvrdataset_M117_1")
OUT = Path(__file__).resolve().parent / "out"
CAP = "21522823480.log"

caps = {c.path.name: c for c in ds.discover_captures(DATASET)}
cap = caps[CAP]
left, right = ds.rgb_streams(cap)
L = [f.timestamp for f in left.frames]
R = [f.timestamp for f in right.frames]

def phase_median(ts_a, ts_b):
    gaps = []
    for t in ts_a:
        i = bisect.bisect_left(ts_b, t)
        cands = [ts_b[j] - t for j in (i - 1, i) if 0 <= j < len(ts_b)]
        gaps.append(min(cands, key=abs) / 1e6)
    stable = gaps[len(gaps) // 20:]
    return gaps, statistics.median(stable), min(stable), max(stable)

gaps_ms, med, s_min, s_max = phase_median(L, R)
paired = sum(1 for g in gaps_ms if g <= 1.0)

# ── 全相机两两相位差矩阵（按 MetaInfo 去重，打包流共享同一时间轴）──
metas = {}
for s in cap.streams.values():
    key = str(s.meta)
    metas.setdefault(key, (s.cam_dir.name, [f.timestamp for f in s.frames]))
pairs_matrix = []
keys = list(metas)
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        _, ta = metas[keys[i]]
        _, tb = metas[keys[j]]
        _, pm, pmin, pmax = phase_median(ta, tb)
        pairs_matrix.append({"相机目录 A": metas[keys[i]][0], "相机目录 B": metas[keys[j]][0],
                             "相位差中位 ms": round(pm, 2), "稳定段范围 ms": f"{pmin:.2f}~{pmax:.2f}"})

# ── 漂移分段表（10 段）──
seg = []
n = len(gaps_ms)
for k in range(10):
    part = gaps_ms[k * n // 10:(k + 1) * n // 10]
    seg.append({"分段": f"{k * 10}% ~ {(k + 1) * 10}%", "帧范围": f"{k * n // 10}~{(k + 1) * n // 10 - 1}",
                "中位 ms": f"{statistics.median(part):.2f}", "最小 ms": f"{min(part):.2f}", "最大 ms": f"{max(part):.2f}"})

# ── 逐帧配对明细 ──
detail = [{"帧序号": i, "左时间戳 ns": L[i], "最近右帧偏差 ms": round(gaps_ms[i], 3),
           "可配对(≤1ms)": "是" if gaps_ms[i] <= 1.0 else "否"} for i in range(n)]

summary = Summary(
    point_id="time_alignment",
    stats={
        "capture": CAP, "left": left.name, "right": right.name,
        "left_frames": len(L), "right_frames": len(R),
        "pair_tolerance_ms": 1.0, "paired_frames": paired,
        "phase_median_ms": round(med, 3),
        "phase_min_ms": round(s_min, 3), "phase_max_ms": round(s_max, 3),
        "suggested_right_offset_ms": round(-med, 3),
    },
)
summary.fail(
    "TIMESTAMP_OFFSET_STABLE",
    f"{left.name} / {right.name} 相位差中位 {med:.2f}ms，全程恒定（启动瞬态已剔除），"
    f"{paired}/{len(L)} 对满足 ≤1ms 配对。",
    f"属时钟基准偏移。配置 right_offset_ms={-med:.2f} 后复跑极线检查；"
    "若复跑仍大面积超标，继续跑「RGB 同步根因判定」区分真实曝光异步。",
)
summary.links = [
    {"point_id": "epipolar", "hint": "带 offset 复跑极线检查"},
    {"point_id": "rgb_sync", "hint": "RGB 同步根因判定"},
]
summary.problems = [
    {"pair": "rgb-left ↔ rgb-right", "phase_median_ms": round(med, 2),
     "paired": f"{paired}/{len(L)}", "verdict": "时钟偏移，可配 offset"}
]

sections = [
    "<div class='card'><h2>本次实际数据</h2>" + kv_table([
        ("采集会话", CAP),
        ("相机对", f"{left.name} ↔ {right.name}"),
        ("输入帧（左 / 右）", f"{len(L)} / {len(R)}"),
        ("可配对帧（≤1ms）", f"{paired} / {len(L)}"),
        ("相位差中位（R-L）", f"{med:.2f} ms"),
        ("相位差稳定段范围", f"{s_min:.2f} ~ {s_max:.2f} ms"),
        ("建议 right_offset_ms", f"{-med:.2f}"),
    ]) + "</div>",
    "<div class='card'><h2>判定阈值与实测对照</h2>" + data_table([
        {"判定项": "可配对率（≤1ms）", "生效阈值": "≥ 90%", "实测值": f"{paired/len(L)*100:.1f}%（{paired}/{len(L)}）", "单项结果": "不符合"},
        {"判定项": "相位差漂移幅度", "生效阈值": "≤ 2ms（稳定=时钟偏移）", "实测值": f"{s_max - s_min:.2f} ms", "单项结果": "符合"},
        {"判定项": "启动瞬态剔除", "生效阈值": "剔除前 5%", "实测值": f"剔除前 {len(gaps_ms)//20} 帧", "单项结果": "—"},
    ]) + "</div>",
    "<div class='card'><h2>逐帧相位差（ms）</h2>"
    + svg_chart([("相位差", gaps_ms, "#1675ad")],
                x_label="帧序号", y_label="ms",
                hlines=[(1.0, "#c62828", "配对阈值 1ms")])
    + "<p>首帧 165ms 为启动瞬态（采集器初始化），随后锁定在 33.04ms 不漂移 → 时钟基准偏移特征，非真实曝光异步。</p></div>",
    "<div class='card'><h2>漂移分段表（按时间 10 段）</h2>" + data_table(seg)
    + "<p>各段中位数一致（33.04ms），无漂移 → 排除时钟漂移；恒定偏移可安全用 offset 补偿。</p></div>",
    "<div class='card'><h2>全相机两两相位差矩阵</h2>" + data_table(pairs_matrix)
    + "<p>Camera8 / Camera9 为打包双相机流（trackingA+B、ctrl-trackingA+B），同一 MetaInfo 时间轴，天然同相。RGB 两路独立 33.04ms 偏移是唯一的异常对。</p></div>",
    "<div class='card'><h2>判定与建议</h2>" + data_table(summary.problems) + "</div>",
    "<div class='card'><h2>逐帧配对明细</h2>" + data_table(detail, limit=500)
    + "</div>",
    "<div class='card'><h2>产物清单</h2><ul>"
    "<li><a href='summary.json'>summary.json</a> — 机器可读结果（status / reason_code / 统计量）</li>"
    "<li><a href='pairs_detail.csv'>pairs_detail.csv</a> — 381 帧完整配对明细（左时间戳 / 偏差 ms / 是否可配对）</li>"
    "<li><a href='matrix.csv'>matrix.csv</a> — 全相机两两相位差矩阵</li></ul></div>",
    "<details class='card'><summary>完整参数与算法说明</summary><pre class='mono'>"
    "配对方式：左帧时间戳 → 右帧最近邻（bisect），容差 1ms\n"
    "稳定段：剔除前 5% 帧（启动瞬态），取中位数\n"
    "偏移判定：漂移幅度 ≤2ms → 时钟基准偏移（TIMESTAMP_OFFSET_STABLE）；&gt;2ms → 疑似漂移/异步（TIMESTAMP_DRIFT）\n"
    "offset 建议：right_offset_ms = -median(稳定段相位差)</pre></details>",
]
render_report("全相机时间对齐矩阵", summary, sections, OUT / "time_alignment")

# ── 聚合报告设计图 ──
agg = Summary(point_id="aggregate", stats={})
agg.warn("2 FAIL / 1 WARN / 2 PASS", "5 个诊断点完成，发现 1 条因果链。", "")
cards = [
    ("time_alignment", "FAIL", "TIMESTAMP_OFFSET_STABLE", "rgb-left/right 恒定偏移 33.04ms，0/381 对可配对", "建议 right_offset_ms=-33.04 后复跑极线"),
    ("rgb_sync", "PASS", None, "质心互相关时延 τ≈0ms → 同时曝光，纯时间戳问题", "无需硬件排查"),
    ("frame_drops", "PASS", None, "4 路相机无断层、nFrame 无跳号、文件数一致", ""),
    ("integrity", "WARN", "ORPHAN_FILES", "Camera5 孤儿文件 ×1（382 文件 vs 381 帧）", "如反复出现检查采集端写盘"),
    ("exposure_health", "PASS", None, "AEC 前 2 帧收敛（2.9→6.7ms），iso ≤1200 无顶格", ""),
]
chain = ("<div class='card'><h2>因果链</h2><p>对齐矩阵发现恒定偏移 33.04ms → 互相关确认同时曝光（τ≈0）→ "
         "判定<b>纯时钟基准偏移</b> → 配置 right_offset_ms=-33.04 → 带 offset 复跑极线即可放行。</p></div>")
_COLOR = {"FAIL": "#c62828", "WARN": "#b8860b", "PASS": "#177245"}
rows = "".join(
    "<div class='card' style='border-left:4px solid " + _COLOR[s] + "'>"
    + "<b>" + p + "</b> <span class='badge b-" + s + "'>" + s + "</span>"
    + (" <code>" + c + "</code>" if c else "")
    + "<p class='msg'>" + m + "</p>"
    + ("<p class='sugg'>建议：" + sg + "</p>" if sg else "")
    + "</div>"
    for p, s, c, m, sg in cards
)
render_report("聚合报告 · qvrdataset_M117_1 · " + CAP, agg, [chain, rows], OUT / "index")

print("written:", OUT / "time_alignment/report.html")
print("written:", OUT / "index/report.html")
