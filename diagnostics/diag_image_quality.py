#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""图像质量：黑帧/过曝/欠曝直方图统计 + 运动模糊（Laplacian 清晰度）。

判定逻辑（抽样 ≤120 帧/路，均匀时间分层）：
  - 黑帧：平均亮度 < 8；过曝：>250 像素占比 > 30%；欠曝：平均亮度 < 30
    单类异常占比 >5% → FAIL（曝光失控），>0 → WARN
  - 模糊：Laplacian 方差 < 该路中位数 × 0.3 的帧 → 模糊帧集合；
    占比 >10% → WARN（运动模糊/对焦异常），单帧记录进问题集合
  - 最差帧缩略图（最多 4 张）内嵌报告作为视觉证据

退出码: 0=PASS/WARN, 1=FAIL, 2=数据不足/ERROR
"""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, render_report, svg_chart

MAX_SAMPLE = 120
BLACK_MEAN = 8.0
DARK_MEAN = 30.0
OVEREXP_PCT = 30.0
FAIL_FRAC = 0.05
BLUR_FACTOR = 0.3
BLUR_WARN_FRAC = 0.10


def read_gray(path):
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def analyze_stream(cam_dir, frames, image_size):
    idx = np.linspace(0, len(frames) - 1, min(MAX_SAMPLE, len(frames)), dtype=int)
    sampled = [frames[i] for i in idx]
    means, lap_vars, overexp_pcts, records = [], [], [], []
    worst = []  # (penalty, kind, frame, img_small)
    for fr in sampled:
        path = cam_dir / fr.filename
        img = read_gray(path)
        if img is None:
            records.append({"frame": fr, "error": True})
            continue
        mean = float(img.mean())
        over = float((img > 250).mean() * 100)
        lap = float(cv2.Laplacian(img, cv2.CV_64F).var())
        means.append(mean)
        overexp_pcts.append(over)
        lap_vars.append(lap)
        rec = {"frame": fr, "mean": mean, "over": over, "lap": lap}
        records.append(rec)
        if mean < BLACK_MEAN:
            worst.append((BLACK_MEAN - mean, "黑帧", fr, img))
        elif over > OVEREXP_PCT:
            worst.append((over - OVEREXP_PCT, "过曝", fr, img))
    lap_median = float(np.median(lap_vars)) if lap_vars else 0.0
    # 跳过启动段（AEC 收敛窗口）：前 max(3, 5%) 帧不参与黑帧/欠曝/模糊判定，
    # 启动帧曝光未稳是采集固有现象，由 exposure_health 的 AEC 收敛项专门评估
    skip = max(3, len(sampled) // 20)
    eval_records = records[skip:]
    blurry = []
    for rec in eval_records:
        if rec.get("error"):
            continue
        if lap_median and rec["lap"] < lap_median * BLUR_FACTOR:
            rec["blurry"] = True
            blurry.append(rec)
            worst.append((lap_median * BLUR_FACTOR - rec["lap"], "模糊", rec["frame"],
                          read_gray(cam_dir / rec["frame"].filename)))
    return {
        "n_sampled": len(sampled),
        "n_eval": len(eval_records),
        "mean_series": [round(m, 1) for m in means],
        "lap_series": [round(v, 0) for v in lap_vars],
        "lap_median": round(lap_median, 0),
        "black": [r for r in eval_records if not r.get("error") and r["mean"] < BLACK_MEAN],
        "overexp": [r for r in eval_records if not r.get("error") and r["over"] > OVEREXP_PCT],
        "dark": [r for r in eval_records if not r.get("error") and r["mean"] < DARK_MEAN],
        "blurry": blurry,
        "decode_errors": [r for r in eval_records if r.get("error")],
        "worst": sorted(worst, key=lambda w: -w[0])[:4],
    }


def thumb_b64(img, width=480):
    h, w = img.shape
    small = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buf.tobytes()).decode() if ok else None


def main():
    parser = base_parser("image_quality", __doc__)
    args = parser.parse_args()

    summary = Summary(point_id="image_quality")
    caps = ds.discover_captures(args.dataset)
    if not caps:
        summary.error("DATASET_NOT_FOUND", "未找到采集数据")
        summary.write(args.output)
        render_report("图像质量", summary, [], args.output)
        return summary.exit_code

    rows, problems, charts, thumbs = [], [], [], []
    for cap in caps:
        groups = {}
        for s in cap.streams.values():
            groups.setdefault(s.cam_dir, []).append(s)
        for cam_dir, streams in sorted(groups.items(), key=lambda kv: kv[0].name):
            r = analyze_stream(cam_dir, streams[0].frames, streams[0].image_size)
            r["capture"] = cap.path.name
            r["cam_dir"] = cam_dir.name
            r["cameras"] = ",".join(s.name for s in streams)
            rows.append(r)
            charts.append((f"{cam_dir.name} 亮度", r["mean_series"], "#2563eb"))
            charts.append((f"{cam_dir.name} 清晰度", r["lap_series"], "#d97706"))
            n = max(r["n_eval"], 1)
            for kind, key in [("黑帧", "black"), ("过曝", "overexp"), ("欠曝", "dark"), ("模糊", "blurry")]:
                items = r[key]
                if not items:
                    continue
                frac = len(items) / n
                sev = "FAIL" if kind in ("黑帧", "过曝") and frac > FAIL_FRAC else "WARN"
                problems.append({
                    "capture": cap.path.name, "cam": cam_dir.name, "check": kind,
                    "detail": f"{len(items)}/{n}（{frac * 100:.1f}%）帧，"
                              f"例：ts={items[0]['frame'].timestamp}",
                    "severity": sev,
                })
            if r["decode_errors"]:
                problems.append({
                    "capture": cap.path.name, "cam": cam_dir.name, "check": "图像解码失败",
                    "detail": f"{len(r['decode_errors'])}/{r['n_sampled']} 帧无法解码",
                    "severity": "FAIL",
                })
            for penalty, kind, fr, img in r["worst"]:
                if img is not None:
                    b64 = thumb_b64(img)
                    if b64:
                        thumbs.append({"capture": cap.path.name, "cam": cam_dir.name,
                                       "kind": kind, "ts": fr.timestamp, "b64": b64})

    fails = [p for p in problems if p["severity"] == "FAIL"]
    warns = [p for p in problems if p["severity"] == "WARN"]
    if fails:
        reasons = sorted({p["check"] for p in fails})
        summary.fail("IMAGE_QUALITY_FAILED",
                     "；".join(f"{p['capture']} {p['cam']} {p['check']}：{p['detail']}" for p in fails),
                     "黑帧/过曝大面积出现说明曝光失控；解码失败说明文件损坏。"
                     "此类数据会导致板检测大面积失败，需改善光照/采集器后重新采集。")
    elif warns:
        kinds = sorted({p["check"] for p in warns})
        summary.warn("IMAGE_QUALITY_WARNINGS",
                     f"{len(warns)} 项警告：" + "；".join(kinds),
                     "少量异常帧可不参与判定；持续模糊通常对应高速运动段，放慢动作可改善。")
    summary.stats = {"cameras": len(rows), "fail": len(fails), "warn": len(warns)}
    summary.problems = problems

    sections = [
        "<div class='card'><h2>各路相机概览（抽样）</h2>" + data_table([
            {"采集": r["capture"], "目录": r["cam_dir"], "相机": r["cameras"],
             "抽样帧": r["n_sampled"], "黑帧": len(r["black"]), "过曝": len(r["overexp"]),
             "欠曝": len(r["dark"]), "模糊": len(r["blurry"]),
             "清晰度中位": r["lap_median"], "解码失败": len(r["decode_errors"])}
            for r in rows
        ]) + "</div>",
        "<div class='card'><h2>亮度与清晰度曲线（抽样帧）</h2>"
        + svg_chart(charts, x_label="抽样帧序号")
        + "<p>清晰度（Laplacian 方差）大幅低于该路中位数的帧即模糊帧，通常对应高速运动段。</p></div>",
    ]
    if thumbs:
        sections.append(
            "<div class='card'><h2>最差帧缩略图证据</h2>"
            + "".join(
                f"<div style='display:inline-block;margin:6px 10px 6px 0;vertical-align:top'>"
                f"<div style='font-size:11px;color:#6b7280'>{t['capture']} · {t['cam']} · {t['kind']} · {t['ts']}</div>"
                f"<img style='width:440px' src='data:image/jpeg;base64,{t['b64']}'></div>"
                for t in thumbs)
            + "</div>")
    sections.append("<div class='card'><h2>问题集合</h2>" + data_table(problems) + "</div>")
    summary.write(args.output)
    render_report("图像质量", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
