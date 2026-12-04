#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""聚合报告：读取各诊断点 summary.json，生成 index.html + 因果链规则引擎。

用法:
  python aggregate.py --reports-dir <dir> --output <dir>

规则引擎：
  R1 时间对齐发现恒定偏移 → 建议 offset → 复验极线；极线已跑则闭环评价
     （median 过 p95 炸 → 疑似运动帧异步 → 转 RGB 同步根因）
  R2 RGB 同步判定真实曝光异步 → 硬件问题结论（联动极线 p95 证据）
  R3 丢帧三层 FAIL → 根因分类直通（传感器丢帧/打时间戳异常/拷贝丢失）
  R4 板覆盖检测率不足 + 图像质量模糊帧 → 运动模糊根因（区别于曝光根因）
  R5 E2 转换闸门拒绝 → 转换失败原因直通
  R6 独立故障解耦：转换拒绝与硬件问题并存时，明确"两个独立问题、两条处置路径"，
     避免维修工把数据完整性缺陷当成硬件病的症状（或反之）
  R7 孤儿文件 + validate Frame数≠图像数 → 采集收尾/拷贝不完整（非传感器丢帧）
  R8 IMU 零偏交叉确认：静态实测超标 + 标定结果 bias 超标 → 硬件结论坐实
  R9 E2 视频数据集诊断 FAIL → 转换失败原因直通（e2_raw 版 R5）
  R10 环境自检 FAIL → 环境问题优先：ffmpeg/python 缺失会让依赖它的诊断点失真
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.contract import Summary, base_parser
from common.report import data_table, render_report


def load_points(reports_dir: Path):
    points = {}
    for f in sorted(reports_dir.glob("*/summary.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            points[data["point_id"]] = data
        except (json.JSONDecodeError, KeyError):
            continue
    return points


def run_chain_rules(points):
    """因果链规则引擎。返回规则命中列表。"""
    chains = []
    ta = points.get("time_alignment")
    ep = points.get("epipolar")
    rs = points.get("rgb_sync")
    fd = points.get("frame_drops")
    bc = points.get("board_coverage")
    iq = points.get("image_quality")
    e2 = points.get("e2_convert")

    # R1：恒定偏移 → offset → 极线复验闭环
    if ta and ta["status"] == "FAIL" and ta.get("reason_code") and \
            "TIMESTAMP_OFFSET_STABLE" in ta["reason_code"]:
        offset = (ta.get("stats") or {}).get("suggested_offset_ms")
        chain = {"rule": "R1", "title": "恒定时间偏移 → offset 复验链",
                 "evidence": ta["message"],
                 "conclusion": f"时钟基准偏移，offset 建议 {offset}ms",
                 "action": "带 offset 复跑极线检查", "status": "OPEN"}
        if ep:
            stats = ep.get("stats") or {}
            if ep["status"] == "PASS":
                chain.update(status="RESOLVED",
                             conclusion="offset 复验极线 PASS，时间偏移是唯一问题，数据可用")
            elif ep["status"] == "FAIL":
                chain.update(
                    status="ESCALATED",
                    conclusion=f"offset 复验 median={stats.get('median_px')}px 通过但 "
                               f"p95={stats.get('p95_px')}px 超标：静止帧已救回，"
                               "运动帧误差爆炸，疑似真实曝光异步"
                               "（median 通过同时说明标定几何无问题，不要重标）",
                    action="跑「RGB 同步根因判定」确认是否硬件问题")
            elif ep["status"] == "INSUFFICIENT_DATA":
                chain.update(status="OPEN", conclusion="极线复验数据仍不足：" + ep["message"])
        chains.append(chain)

    # R2：真实曝光异步 → 硬件结论
    if rs and rs["status"] == "FAIL" and rs.get("reason_code") == "REAL_EXPOSURE_ASYNC":
        delta = (rs.get("stats") or {}).get("delta_ms")
        score = (rs.get("stats") or {}).get("corr_score")
        chain = {"rule": "R2", "title": "真实曝光异步 → 硬件判定",
                 "evidence": rs["message"],
                 "conclusion": f"δ={delta}ms（相关系数 {score}），左右 RGB 不同步曝光，"
                               "offset 无法救运动帧",
                 "action": "按硬件不良处理：查 sensor 主从/FSIN 同步配置", "status": "RESOLVED"}
        if ep and ep["status"] == "FAIL":
            stats = ep.get("stats") or {}
            chain["evidence"] += (f"；佐证：极线 median {stats.get('median_px')}px 通过而 "
                                  f"p95 {stats.get('p95_px')}px 超标，与运动帧异步一致")
        chains.append(chain)

    # R3：丢帧根因直通
    if fd and fd["status"] == "FAIL":
        chains.append({"rule": "R3", "title": "丢帧根因分类",
                       "evidence": fd["message"],
                       "conclusion": fd["reason_code"],
                       "action": fd["suggestion"], "status": "OPEN"})

    # R4：板检测不足 × 模糊帧 → 运动模糊根因
    if bc and bc["status"] == "FAIL" and iq and \
            any("模糊" in p.get("check", "") for p in iq.get("problems", [])):
        blur = [p for p in iq["problems"] if "模糊" in p.get("check", "")]
        chains.append({"rule": "R4", "title": "板检测不足 → 运动模糊根因",
                       "evidence": bc["message"] + "；模糊帧：" +
                                   "；".join(p["detail"] for p in blur[:2]),
                       "conclusion": "板检测失败与模糊帧集合重叠，根因为运动模糊而非曝光异常",
                       "action": "放慢采集动作、保持靶标在视野中央后重新采集", "status": "RESOLVED"})

    # R5：转换闸门拒绝直通
    if e2 and e2["status"] == "FAIL":
        chains.append({"rule": "R5", "title": "转换失败原因",
                       "evidence": e2["message"],
                       "conclusion": e2["reason_code"],
                       "action": e2["suggestion"], "status": "OPEN"})

    # R6：独立故障解耦——转换拒绝与硬件/时序问题并存时，明确两条独立处置路径
    timing_fail = any(p and p["status"] == "FAIL" for p in (ta, rs, ep))
    if e2 and e2["status"] == "FAIL" and timing_fail:
        chains.append({
            "rule": "R6", "title": "独立故障解耦（数据完整性 × 硬件/时序）",
            "evidence": f"e2_convert: {e2['message'][:100]}；同时存在时序/硬件类 FAIL",
            "conclusion": "这是两个相互独立的问题：① 数据集结构缺陷（转换闸门拒绝，修数据即可）"
                          "② 硬件/时序异常（修设备或重采）。修设备不会让这份数据通过转换，"
                          "修数据也治不了硬件病",
            "action": "① 按 e2_convert 列出的相机清单修复 Frame 记录/图像文件后重跑 e2_convert 复验；"
                      "② 硬件问题按其规则链结论处置，不要用重采数据来验证",
            "status": "OPEN"})

    # R7：孤儿文件 + validate 帧数不符 → 采集收尾/拷贝不完整（区别于传感器丢帧）
    def has_orphan(p):
        return p and ("ORPHAN" in (p.get("reason_code") or "") or
                      any("孤儿" in (pr.get("detail", "") + pr.get("check", ""))
                          for pr in p.get("problems", [])))

    orphan_points = [p for p in (fd, points.get("integrity")) if has_orphan(p)]
    if orphan_points:
        ev = "；".join(p["message"][:120] for p in orphan_points)
        chains.append({
            "rule": "R7", "title": "孤儿文件 → 采集收尾/拷贝不完整",
            "evidence": ev,
            "conclusion": "MetaInfo 未引用的图像文件（孤儿文件）说明图像已落盘但未被登记，"
                          "指向采集收尾中断或拷贝不完整，不是传感器丢帧",
            "action": "核对采集流程是否正常结束；拷贝后校验文件数与 MetaInfo 一致性；"
                      "孤儿文件可按时间戳补登记或剔除后重跑数据集体检",
            "status": "OPEN"})

    # R8：IMU 零偏交叉确认（静态实测 × 标定求解）
    isb = points.get("imu_static_bias")
    ca = points.get("calib_audit")
    if isb and isb["status"] == "FAIL":
        chain = {"rule": "R8", "title": "IMU 零偏超标 → 硬件初筛",
                 "evidence": isb["message"],
                 "conclusion": "静止段实测零偏超阈值，排除运动干扰，指向 IMU 硬件",
                 "action": "按 M13/M14 送修；重标通常无法消除零偏",
                 "status": "OPEN"}
        if ca and ca["status"] == "FAIL":
            fc = ca.get("stats", {}).get("fail_codes") or []
            if any(c in (23, 24) for c in fc):
                chain.update(
                    conclusion="静止段实测与标定求解的 bias 双双超标（两种独立测量互证），IMU 硬件零偏坐实",
                    status="RESOLVED")
        chains.append(chain)

    # R9：E2 视频数据集诊断 FAIL → 转换失败原因直通（e2_raw 版 R5）
    e2v = points.get("e2_video")
    if e2v and e2v["status"] == "FAIL":
        codes = (e2v.get("stats") or {}).get("related_codes") or []
        chains.append({"rule": "R9", "title": "E2 视频数据集问题定位",
                       "evidence": e2v["message"],
                       "conclusion": f"转换/标定将在对应环节失败（{'、'.join(codes)}）",
                       "action": e2v["suggestion"], "status": "OPEN"})

    # R10：环境自检 FAIL → 环境问题优先（会污染其他诊断点结果）
    env = points.get("env_check")
    if env and env["status"] == "FAIL":
        codes = (env.get("stats") or {}).get("related_codes") or []
        chains.append({"rule": "R10", "title": "环境问题优先处理",
                       "evidence": env["message"],
                       "conclusion": f"运行环境不满足（{'、'.join(codes)}）："
                                     "缺 ffmpeg 会让视频类检查无法执行，缺 cv2 会让图像类检查失真",
                       "action": "先修复环境再重跑受影响的诊断点，不要据现有结果下硬件结论",
                       "status": "OPEN"})
    return chains


def main():
    import argparse

    parser = argparse.ArgumentParser(prog="diag_aggregate", description=__doc__)
    parser.add_argument("--reports-dir", type=Path, required=True,
                        help="各诊断点输出目录的父目录（含 */summary.json）")
    parser.add_argument("--output", type=Path, required=True, help="输出目录")
    args = parser.parse_args()

    points = load_points(args.reports_dir)
    chains = run_chain_rules(points)

    summary = Summary(point_id="aggregate")
    fails = [p for p in points.values() if p["status"] == "FAIL"]
    warns = [p for p in points.values() if p["status"] == "WARN"]
    if fails:
        summary.fail("AGGREGATE_FAIL",
                     f"{len(points)} 个诊断点完成：{len(fails)} FAIL / {len(warns)} WARN，"
                     f"命中 {len(chains)} 条因果链。")
    elif warns:
        summary.warn("AGGREGATE_WARN",
                     f"{len(points)} 个诊断点完成：{len(warns)} 项警告，无 FAIL。")
    summary.stats = {"points": len(points), "fail": len(fails), "warn": len(warns),
                     "chains": len(chains)}

    STATUS_COLOR = {"PASS": "#16a34a", "WARN": "#d97706", "FAIL": "#dc2626",
                    "INSUFFICIENT_DATA": "#7c6f10", "ERROR": "#6b7280"}
    CHAIN_BADGE = {"OPEN": "待处理", "ESCALATED": "已升级", "RESOLVED": "已闭环"}

    sections = []
    if chains:
        cards = "".join(
            f"<div class='card' style='border-left:2px solid #2563eb'>"
            f"<b>[{c['rule']}] {c['title']}</b>　<span class='badge b-WARN'>{CHAIN_BADGE[c['status']]}</span>"
            f"<p class='msg'>证据：{c['evidence']}</p>"
            f"<p class='msg'>结论：{c['conclusion']}</p>"
            f"<p class='sugg'><b>行动</b>　{c['action']}</p></div>"
            for c in chains)
        sections.append(f"<div class='card'><h2>因果链（规则引擎命中 {len(chains)} 条）</h2>{cards}</div>")

    # 排除方向：PASS 的诊断点 = 已排除的故障域，避免维修工在健康方向上浪费排查
    passes = [p for p in points.values() if p["status"] == "PASS"]
    if passes:
        items = "".join(f"<li><b>{p['point_id']}</b>：{p.get('message') or '未见异常'}</li>"
                        for p in passes)
        sections.append(
            f"<div class='card'><h2>已排除方向（{len(passes)} 项 PASS）</h2>"
            f"<p>以下故障域已验证健康，排查时不必再花时间：</p><ul>{items}</ul></div>")

    # 次要发现：WARN 单独归类（被 R4 升级为根因证据的模糊帧除外，避免重复误导）
    if warns:
        items = "".join(
            f"<li><b>{p['point_id']}</b> <code>{p.get('reason_code') or ''}</code>："
            f"{p.get('message') or ''}"
            + (f"<br>建议：{p['suggestion']}" if p.get("suggestion") else "") + "</li>"
            for p in warns)
        sections.append(
            f"<div class='card'><h2>次要发现（{len(warns)} 项 WARN，优先级低于上述因果链）</h2>"
            f"<p>警告项通常不影响主结论；主问题解决后建议复查：</p><ul>{items}</ul></div>")

    # INSUFFICIENT_DATA 单列：这些方向是"没查成"而不是"没问题"，防止误判为健康
    insuff = [p for p in points.values() if p["status"] in ("INSUFFICIENT_DATA", "ERROR")]
    if insuff:
        items = "".join(f"<li><b>{p['point_id']}</b>：{p.get('message') or ''}</li>"
                        for p in insuff)
        sections.append(
            f"<div class='card'><h2>未能完成检查（{len(insuff)} 项，注意：不是 PASS）</h2>"
            f"<p>这些方向尚未排除，补齐数据/环境后需重跑：</p><ul>{items}</ul></div>")

    sections.append(
        "<div class='card'><h2>各诊断点结果</h2>"
        + "".join(
            f"<div class='card' style='border-left:2px solid {STATUS_COLOR.get(p['status'], '#6b7280')}'>"
            f"<b>{p['point_id']}</b> <span class='badge b-{p['status']}'>{p['status']}</span>"
            + (f" <code>{p['reason_code']}</code>" if p.get("reason_code") else "")
            + f"<span style='float:right'><a href='{p['point_id']}/report.html'>详细报告</a></span>"
            + (f"<p class='msg'>{p['message']}</p>" if p.get("message") else "")
            + (f"<p class='sugg'><b>建议</b>　{p['suggestion']}</p>" if p.get("suggestion") else "")
            + "</div>"
            for p in points.values())
        + "</div>")
    summary.write(args.output)
    render_report("聚合报告", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
