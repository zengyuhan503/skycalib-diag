#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自包含 HTML 报告渲染：统一风格 + SVG 图表 + 表格助手。"""
from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_CSS = """
body{font:14px/1.65 -apple-system,"Segoe UI","Microsoft YaHei",system-ui,sans-serif;background:#ffffff;color:#111827;max-width:1080px;margin:0 auto;padding:40px 32px}
h1{font-size:20px;font-weight:600;margin:0 0 4px;letter-spacing:-0.01em}
h2{font-size:14px;font-weight:600;margin:28px 0 10px;color:#111827}
h3{font-size:13px;font-weight:600;margin:16px 0 6px;color:#374151}
.subtitle{font-size:12px;color:#9ca3af;margin-bottom:24px}
.badge{display:inline-flex;align-items:center;gap:6px;padding:2px 10px;border-radius:999px;font-weight:500;font-size:12px;border:1px solid}
.badge::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.b-PASS{color:#16a34a;background:#f0fdf4;border-color:#bbf7d0}
.b-WARN{color:#d97706;background:#fffbeb;border-color:#fde68a}
.b-FAIL{color:#dc2626;background:#fef2f2;border-color:#fecaca}
.b-INSUFFICIENT_DATA{color:#7c6f10;background:#fefce8;border-color:#fde047}
.b-ERROR{color:#6b7280;background:#f9fafb;border-color:#e5e7eb}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:18px 22px;margin:14px 0}
.msg{font-size:14px;font-weight:500;white-space:pre-wrap;margin:8px 0 4px}
.sugg{color:#6b7280;font-size:13px}.sugg b{color:#d97706;font-weight:500}
code{background:#f3f4f6;padding:1px 7px;border-radius:4px;font-size:12px;color:#374151;font-family:ui-monospace,Consolas,monospace}
table{border-collapse:collapse;width:100%;background:#fff;margin:6px 0;font-size:13px}
th,td{border-bottom:1px solid #e5e7eb;padding:6px 10px;text-align:left}
th{color:#6b7280;font-weight:500;font-size:12px;border-bottom:1px solid #d1d5db}
tr:last-child td{border-bottom:none}
td{color:#111827}
.bad{color:#dc2626;font-weight:600}.good{color:#16a34a;font-weight:600}
.mono{font-family:ui-monospace,Consolas,monospace;font-size:12px;color:#374151}
details{margin:10px 0}summary{cursor:pointer;font-weight:500;color:#6b7280;font-size:13px}
img{max-width:100%;border:1px solid #e5e7eb;border-radius:6px}
.links a{margin-right:14px;color:#2563eb;text-decoration:none}
a{color:#2563eb}
ul{margin:6px 0;padding-left:20px}
"""

_STATUS_CN = {"PASS": "通过", "WARN": "警告", "FAIL": "不通过", "INSUFFICIENT_DATA": "数据不足", "ERROR": "运行异常"}


def esc(v: Any) -> str:
    return html.escape(str(v))


def kv_table(rows: Sequence[Tuple[str, Any]]) -> str:
    return "<table>" + "".join(
        f"<tr><th style='width:260px'>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in rows
    ) + "</table>"


def data_table(rows: Sequence[Dict[str, Any]], columns: Optional[Sequence[str]] = None,
               labels: Optional[Dict[str, str]] = None, limit: int = 500) -> str:
    if not rows:
        return "<p>无记录。</p>"
    cols = list(columns or rows[0].keys())
    head = "".join(f"<th>{esc((labels or {}).get(c, c))}</th>" for c in cols)
    body = "".join(
        "<tr>" + "".join(f"<td>{esc(row.get(c, '—'))}</td>" for c in cols) + "</tr>"
        for row in rows[:limit]
    )
    tail = f"<p>仅展示前 {limit} 条，共 {len(rows)} 条，完整数据见产物文件。</p>" if len(rows) > limit else ""
    return f"<table><tr>{head}</tr>{body}</table>{tail}"


def img_b64(data: bytes, mime: str = "image/jpeg") -> str:
    return f"<img src='data:{mime};base64,{base64.b64encode(data).decode()}'>"


def img_file_b64(path: Path, mime: str = "image/jpeg") -> str:
    return img_b64(Path(path).read_bytes(), mime)


def svg_chart(series: Sequence[Tuple[str, Sequence[Optional[float]], str]],
              xs: Optional[Sequence[Any]] = None,
              x_label: str = "", y_label: str = "",
              hlines: Sequence[Tuple[float, str, str]] = (),
              width: int = 820, height: int = 320,
              log_y: bool = False) -> str:
    """折线图。series: [(名称, y 值序列, 颜色)]；hlines: [(y, 颜色, 标注)]。log_y 对数纵轴。"""
    import math

    all_y = [v for _, vals, _ in series for v in vals if v is not None]
    if not all_y:
        return "<p>无图表数据。</p>"
    pad_l, pad_b, pad_t = 60, 36, 16
    n = max(len(vals) for _, vals, _ in series)
    xs = xs or list(range(n))
    lo, hi = min(all_y), max(all_y)
    if log_y:
        lo = max(lo, 1e-6)
        trans = lambda v: math.log10(max(v, 1e-6))
        lo_t, hi_t = trans(lo), trans(hi)
    else:
        trans = lambda v: v
        if hi == lo:
            hi = lo + 1
        lo_t, hi_t = lo, hi
    span = hi_t - lo_t or 1.0

    def X(i: int) -> float:
        return pad_l + (width - pad_l - 12) * i / max(n - 1, 1)

    def Y(v: float) -> float:
        return pad_t + (height - pad_t - pad_b) * (1 - (trans(v) - lo_t) / span)

    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' style='background:#fff;max-width:{width}px'>"]
    parts.append(f"<path d='M{pad_l} {pad_t} V{height-pad_b} H{width-12}' stroke='#d1d5db' fill='none'/>")
    for name, vals, color in series:
        pts = [(X(i), Y(v)) for i, v in enumerate(vals) if v is not None]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        parts.append(f"<polyline points='{poly}' fill='none' stroke='{color}' stroke-width='1.6'/>")
        if pts:
            parts.append(f"<text x='{pts[-1][0]+4:.0f}' y='{pts[-1][1]:.0f}' font-size='11' fill='{color}'>{esc(name)}</text>")
    for yv, color, label in hlines:
        if lo <= yv <= hi:
            parts.append(f"<path d='M{pad_l} {Y(yv):.1f} H{width-12}' stroke='{color}' stroke-dasharray='5 4'/>")
            parts.append(f"<text x='{pad_l+4:.0f}' y='{Y(yv)-4:.1f}' font-size='11' fill='{color}'>{esc(label)}</text>")
    for frac, lab in [(0, f"{hi:g}"), (1, f"{lo:g}")]:
        y = pad_t + (height - pad_t - pad_b) * frac
        parts.append(f"<text x='4' y='{y+4:.0f}' font-size='11' fill='#6b7280'>{esc(lab)}</text>")
    if x_label:
        parts.append(f"<text x='{width/2:.0f}' y='{height-6}' font-size='12' text-anchor='middle' fill='#6b7280'>{esc(x_label)}</text>")
    if y_label:
        parts.append(f"<text x='14' y='{pad_t+10}' font-size='12' fill='#6b7280'>{esc(y_label)}</text>")
    parts.append("</svg>")
    return "".join(parts)


def render_report(title: str, summary, sections: Sequence[str], output: Path,
                  extra_css: str = "") -> Path:
    """summary: contract.Summary。sections: 已渲染好的 HTML 片段。"""
    badge = f"<span class='badge b-{summary.status}'>{_STATUS_CN[summary.status]}</span>"
    body = [
        f"<h1>{esc(title)}</h1>",
        f"<div class='card'>{badge}"
        + (f" <code>{esc(summary.reason_code)}</code>" if summary.reason_code else "")
        + (f"<p class='msg'>{esc(summary.message)}</p>" if summary.message else "")
        + (f"<p class='sugg'><strong>建议：</strong>{esc(summary.suggestion)}</p>" if summary.suggestion else "")
        + "</div>",
    ]
    if summary.links:
        body.append("<div class='card links'><strong>关联诊断：</strong>" + "".join(
            f"<a href='../{l['point_id']}/report.html'>{esc(l.get('hint') or l['point_id'])}</a>"
            for l in summary.links) + "</div>")
    body.extend(sections)
    text = (
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        f"<title>{esc(title)}</title><style>{_CSS}{extra_css}</style>"
        + "".join(body) + "</html>"
    )
    path = output / "report.html"
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
