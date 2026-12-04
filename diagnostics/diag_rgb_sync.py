#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RGB 同步根因判定：区分时钟基准偏移（offset 可救）与真实曝光异步（硬件问题）。

两条证据链：
  1) 时间戳分析：相位差（R-L）带符号中位数、分段漂移、可配对率
  2) 质心轨迹互相关（不依赖时间戳、不做左右图匹配）：左右各自每帧点阵暗点
     质心构成时间轨迹，1ms 网格插值后互相关求时延 τ。
     符号推导（与 scripts/check_rgb_sync.py 一致）：
       设右时钟基准差 C（右时间戳 = 内容时刻 + C），同索引帧 R-L = δ + C（δ=真实曝光相位差）。
       互相关峰 τ 使 b(t)=a(t+τ)，而 b(t)=a(t-C) → τ = -C。因此 δ = (R-L) + τ。
       δ≈0 → 同时曝光（纯时钟偏移，offset 可救）；
       δ≠0 → 真实曝光异步（offset 只能救静止帧，按硬件问题处理）。

退出码: 0=PASS/WARN, 1=FAIL(真实异步), 2=数据不足/无法判定
"""
import bisect
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, kv_table, render_report, svg_chart

DELTA_SYNC_MS = 5.0   # |δ| 小于此值判定为同时曝光
SCORE_MIN = 0.5       # 互相关相关系数低于此值无法判定


def read_image_gray(path):
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def blob_centroid(path, scale=0.25):
    """每帧点阵暗点质心（中央 ROI + Otsu 自适应阈值）。只用于本相机自己的时间轨迹。"""
    im = read_image_gray(path)
    if im is None:
        return None
    if scale != 1.0:
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = im.shape
    roi = im[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    blur = cv2.GaussianBlur(roi, (3, 3), 0)
    _, thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(thr)
    if len(xs) < 100:
        return None
    return np.array([xs.mean(), ys.mean()], dtype=float)


def timestamp_analysis(ts_l, ts_r):
    """相位差序列（R-L，带符号）、offset 建议、分段漂移、可配对率。"""
    gaps = []
    for t in ts_l:
        i = bisect.bisect_left(ts_r, t)
        cands = [(ts_r[j] - t) / 1e6 for j in (i - 1, i) if 0 <= j < len(ts_r)]
        gaps.append(min(cands, key=abs))
    stable = gaps[len(gaps) // 20:] if len(gaps) > 20 else gaps
    offset = statistics.median(stable) if stable else 0.0
    seg_med = [statistics.median(s) for s in np.array_split(gaps, 5)] if len(gaps) >= 10 else [offset]
    paired = sum(1 for g in gaps if abs(g) <= 1.0)
    return gaps, offset, seg_med, paired


def trajectory_delay(left_frames, right_frames, offset_ms, max_frames=160):
    """左右质心轨迹互相关时延估计。返回 (tau, score, channel, series)。"""
    def sample(frames):
        idx = np.linspace(0, len(frames) - 1, min(max_frames, len(frames)), dtype=int)
        return [frames[i] for i in idx]

    def build(frames):
        ts, cents = [], []
        for t, p in sample(frames):
            c = blob_centroid(p)
            if c is not None:
                ts.append(t / 1e6)   # ms
                cents.append(c)
        return np.array(ts), np.array(cents) if cents else np.empty((0, 2))

    lt, lc = build(left_frames)
    rt, rc = build(right_frames)
    if len(lt) < 20 or len(rt) < 20:
        return None, None, None, {"left_ts": lt, "right_ts": rt}

    t0, t1 = max(lt.min(), rt.min()), min(lt.max(), rt.max())
    grid = np.arange(t0, t1, 1.0)
    if len(grid) < 100:
        return None, None, None, {"left_ts": lt, "right_ts": rt}

    best = None
    series = {"grid": grid, "channels": {}}
    for ch, name in [(1, "Y"), (0, "X")]:
        a = np.interp(grid, lt, lc[:, ch])
        b = np.interp(grid, rt, rc[:, ch])
        if a.std() < 2.0 or b.std() < 2.0:
            continue
        a = a - a.mean()
        b = b - b.mean()
        corr = np.correlate(a, b, mode="full")
        lags = np.arange(-len(b) + 1, len(a))
        norm = np.sqrt((a ** 2).sum() * (b ** 2).sum())
        corr = corr / max(norm, 1e-9)
        i = int(np.argmax(corr))
        tau, score = float(lags[i]), float(corr[i])
        series["channels"][name] = {"tau": tau, "score": score, "a": a, "b": b}
        if best is None or score > best[1]:
            best = (tau, score, name)
    return best, offset_ms, series, None


def main():
    parser = base_parser("rgb_sync", __doc__)
    parser.add_argument("--capture", default=None, help="多会话数据集时指定采集目录名")
    parser.add_argument("--max-frames", type=int, default=160)
    args = parser.parse_args()

    summary = Summary(point_id="rgb_sync")
    caps = ds.discover_captures(args.dataset)
    cap = None
    for c in caps:
        if args.capture and c.path.name != args.capture:
            continue
        left, right = ds.rgb_streams(c)
        if left and right:
            cap, left, right = c, left, right
            break
    if cap is None:
        summary.error("RGB_STREAMS_NOT_FOUND", "未找到含 rgb-left/rgb-right 的采集会话")
        summary.write(args.output)
        render_report("RGB 同步根因判定", summary, [], args.output)
        return summary.exit_code

    left_frames = [(f.timestamp, left.cam_dir / f.filename) for f in left.frames]
    right_frames = [(f.timestamp, right.cam_dir / f.filename) for f in right.frames]
    ts_l = [t for t, _ in left_frames]
    ts_r = [t for t, _ in right_frames]

    gaps, offset, seg_med, paired = timestamp_analysis(ts_l, ts_r)

    # ── 互相关（采样子集的质心轨迹）──
    best, _, series, _ = trajectory_delay(left_frames, right_frames, offset, args.max_frames)
    traj_note = ""
    if best is None:
        tau, score, channel = None, None, None
        delta = None
        traj_note = ("有效帧不足或时间重叠不足" if not series.get("channels")
                     else "两通道轨迹全程静止（波动 <2px），无法用内容法验证时延；"
                          "静止场景下配 offset 后极线 PASS 即说明 offset 有效")
    else:
        tau, score, channel = best
        delta = offset + tau   # δ = (R-L) + τ

    # ── 判定 ──
    if delta is None:
        summary.warn(
            "INDETERMINATE",
            f"{traj_note}。时间戳相位差（R-L）={offset:+.2f}ms，可配对 {paired}/{len(gaps)}。",
            "优先用「全相机时间对齐矩阵」的 offset 建议复跑极线检查，以结果闭环判定。",
        )
    elif score < SCORE_MIN:
        summary.warn(
            "CORRELATION_WEAK",
            f"轨迹相关性弱（{score:.2f} < {SCORE_MIN}），无法可靠判定（图像质量/采集过程异常？）。"
            f"时间戳相位差（R-L）={offset:+.2f}ms。",
            "检查图像质量诊断点；或直接配 offset 复跑极线以结果闭环。",
        )
    elif abs(delta) < DELTA_SYNC_MS:
        summary.status = "PASS"
        summary.message = (
            f"同时曝光：真实曝光相位差 δ={delta:+.1f}ms ≈ 0（相关系数 {score:.2f}，{channel} 通道）。"
            f"时间戳差（R-L）={offset:+.2f}ms 只是时钟基准偏移，配 offset 后运动帧也应可用。")
        summary.suggestion = "按时间对齐矩阵的 offset 建议复跑极线检查即可放行，无需硬件排查。"
        summary.links.append({"point_id": "epipolar", "hint": "带 offset 复跑极线检查"})
    else:
        summary.fail(
            "REAL_EXPOSURE_ASYNC",
            f"真实曝光相位差 δ={delta:+.1f}ms（右{'晚' if delta > 0 else '早'} {abs(delta):.1f}ms）："
            f"左右 RGB 非同步曝光，不是时间戳打错（相关系数 {score:.2f}）。"
            f"offset 只能救静止帧；运动帧左右看到的是不同位姿，极线误差必然大。",
            "查 sensor 主从/FSIN 同步配置、驱动错相调度；该设备按硬件不良处理。",
        )

    summary.stats = {
        "capture": cap.path.name,
        "offset_ms": round(offset, 3),
        "paired": paired, "frames_left": len(ts_l), "frames_right": len(ts_r),
        "tau_ms": tau, "corr_score": score, "channel": channel,
        "delta_ms": (round(delta, 3) if delta is not None else None),
        "seg_median_ms": [round(v, 3) for v in seg_med],
    }
    summary.problems = []

    # ── 报告 ──
    sections = [
        "<div class='card'><h2>时间戳分析</h2>" + kv_table([
            ("采集会话", cap.path.name),
            ("帧数（左 / 右）", f"{len(ts_l)} / {len(ts_r)}"),
            ("相位差（R-L）带符号中位", f"{offset:+.2f} ms"),
            ("分段中位（漂移检查）", " / ".join(f"{v:+.2f}" for v in seg_med)),
            ("不校正可配对（≤1ms）", f"{paired} / {len(gaps)}"),
        ]) + "</div>",
    ]
    if tau is not None:
        sections.append(
            "<div class='card'><h2>图像轨迹互相关（独立证据链）</h2>" + kv_table([
                ("最佳通道", channel),
                ("时延 τ", f"{tau:+.1f} ms"),
                ("相关系数", f"{score:.3f}（阈值 {SCORE_MIN}）"),
                ("时钟基准差 C = -τ", f"{-tau:+.1f} ms"),
                ("真实曝光相位差 δ = (R-L) + τ", f"{delta:+.1f} ms"),
                ("判定阈值", f"|δ| < {DELTA_SYNC_MS}ms → 同时曝光"),
            ]) + "</div>")
        ch = series["channels"][channel]
        corr = np.correlate(ch["a"], ch["b"], mode="full")
        lags = np.arange(-len(ch["b"]) + 1, len(ch["a"]))
        norm = np.sqrt((ch["a"] ** 2).sum() * (ch["b"] ** 2).sum())
        corr = corr / max(norm, 1e-9)
        win = int(200)
        center = int(np.argmax(corr))
        lo, hi = max(center - win, 0), min(center + win, len(corr))
        sections.append(
            "<div class='card'><h2>互相关曲线（峰值窗口 ±200ms）</h2>"
            + svg_chart([("相关系数", corr[lo:hi].tolist(), "#2563eb")],
                        x_label=f"lag ms（峰值 τ={tau:+.1f}）", y_label="corr",
                        hlines=[(SCORE_MIN, "#dc2626", f"判定阈值 {SCORE_MIN}")])
            + "</div>")
    sections.append(
        "<div class='card'><h2>判定逻辑</h2><pre class='mono'>"
        "设右时钟基准差 C（右时间戳 = 内容时刻 + C），同索引帧 R-L = δ + C（δ=真实曝光相位差）。\n"
        "互相关峰 τ 使 b(t)=a(t+τ)，而 b(t)=a(t-C) → τ = -C。因此 δ = (R-L) + τ。\n"
        "δ≈0 → 同时曝光（纯时钟偏移，offset 可救）；δ≠0 → 真实曝光异步（offset 只救静止帧，硬件问题）。</pre></div>")
    summary.write(args.output)
    render_report("RGB 同步根因判定", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
