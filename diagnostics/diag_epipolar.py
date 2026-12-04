#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""极线检查（复验器）：包装 vendor 的 evaluate_rgb_epipolar.py。

职责：
  - 自动定位标定 XML（默认数据集根目录 device_calibration.xml，可 --calibration 覆盖）
  - 自动选择含 rgb-left+rgb-right 的采集会话（多会话数据集默认第一个，可 --capture 指定）
  - 支持 --left-offset-ms/--right-offset-ms 复跑（时间对齐诊断给出 offset 建议后复验）
  - 把原生 summary.json 映射到统一契约，报告链接原生详细报告（逐点/逐帧/可视化全保留）

退出码: 0=PASS, 1=FAIL, 2=INSUFFICIENT_DATA/ERROR
"""
import bisect
import json
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, kv_table, render_report

EVAL_SCRIPT = Path(__file__).resolve().parent / "vendor" / "rgb_epipolar" / "evaluate_rgb_epipolar.py"


def find_calibration(dataset: Path) -> Path | None:
    for cand in [dataset / "device_calibration.xml",
                 dataset / "qvrdataset" / "device_calibration.xml"]:
        if cand.is_file():
            return cand
    return None


def rgb_capture(caps, capture_arg=None):
    """选择含 rgb-left+rgb-right 的采集会话。"""
    for cap in caps:
        if capture_arg and cap.path.name != capture_arg:
            continue
        left, right = ds.rgb_streams(cap)
        if left and right:
            return cap
    return None


def pairing_root_cause(cap, left_off_ms, right_off_ms, max_gap_ms):
    """TIMESTAMP_PAIRING_FAILED 时复算左右时间戳最近邻相位差，给出形态分类。

    最近邻相位差在偏移超过半个帧周期时会出现混叠（配到相邻帧，差值按帧周期跳变），
    因此先做一轮全局对齐再评估残差：残差收敛 = 恒定偏移（offset 可修）；
    残差仍单调变化 = 时钟漂移；其余 = 丢帧/跳变。
    """
    left, right = ds.rgb_streams(cap)
    lt = [f.timestamp + left_off_ms * 1e6 for f in left.frames]
    rt = sorted(f.timestamp + right_off_ms * 1e6 for f in right.frames)
    if not lt or not rt:
        return None

    def nearest_gaps(rt_seq):
        out = []
        for t in lt:
            i = bisect.bisect_left(rt_seq, t)
            cands = [(rt_seq[j] - t) / 1e6 for j in (i - 1, i) if 0 <= j < len(rt_seq)]
            if cands:
                out.append(min(cands, key=abs))
        return out

    gaps = nearest_gaps(rt)
    if not gaps:
        return None
    stable = gaps[len(gaps) // 20:] if len(gaps) > 20 else gaps
    med = statistics.median(stable)

    # 一轮全局对齐，消除混叠后看残差
    rt_aligned = [t - med * 1e6 for t in rt]
    gaps2 = nearest_gaps(rt_aligned)
    stable2 = gaps2[len(gaps2) // 20:] if len(gaps2) > 20 else gaps2
    resid_med = statistics.median(stable2)
    total_offset = med + resid_med
    res_ok = sum(1 for v in stable2 if abs(v) <= 2.0)
    res_ratio = res_ok / len(stable2)
    bad_n = len(stable2) - res_ok
    resid_min, resid_max = min(stable2), max(stable2)
    half = len(stable2) // 2
    drift = (statistics.median(stable2[half:]) - statistics.median(stable2[:half])) if half else 0.0

    # 帧周期（左相机相邻帧间隔中位）
    li = [(lt[i + 1] - lt[i]) / 1e6 for i in range(len(lt) - 1)]
    frame_period = statistics.median(li) if li else 0.0

    # 应用当前 offset 后有多少帧能配上对
    within = sum(1 for g in gaps if abs(g) <= max_gap_ms)

    if res_ratio >= 0.95 and abs(drift) <= 1.0:
        tail = (f"另有 {bad_n} 帧残差偏大（疑似局部丢帧段），不影响整体判定。"
                if bad_n else "")
        shape = "恒定时钟基准偏移"
        shape_desc = (
            f"全局对齐 {total_offset:.2f}ms 后，{res_ratio * 100:.1f}% 帧的残差收敛到 ±2ms 内："
            "左右相机各自计时正常，只是时钟零点不同。这属于**软件可修**问题——"
            f"配置 right_offset_ms={-total_offset:.3f} 后重测即可配对。{tail}"
            "（报告头部的相位差范围偏宽是最近邻配对的混叠现象：偏移超过半个帧周期时，"
            "左帧会配到相邻右帧，差值按帧周期跳变，并不代表时钟不稳。）"
        )
        action = ("按建议值配置 offset 重跑本诊断点；若配对恢复但极线误差反而异常，"
                  f"说明 offset 存在 ±k×帧周期（{frame_period:.2f}ms）的整帧歧义，"
                  "可尝试建议值 ±一个帧周期；重跑后若极线仍大面积超标，再跑「RGB 同步根因判定」。")
    elif abs(drift) > 2.0:
        shape = "时钟漂移（相位差随时间单调变化）"
        shape_desc = (
            f"按中位偏移 {med:.2f}ms 全局对齐后，残差仍从前半段到后半段漂移 {drift:+.2f}ms"
            f"（残差范围 {resid_min:.2f}~{resid_max:.2f}ms）。"
            "这不是固定零点差，而是两边时钟**走得不一样快**（不同源时钟/晶振偏差），"
            "任何固定 offset 都只能救回一部分帧。"
        )
        action = "先跑「全相机时间对齐矩阵」看漂移曲线与每相机 offset；再跑「RGB 同步根因判定」确认是否硬件异步。"
    else:
        shape = "相位差跳变/抖动（非恒定）"
        shape_desc = (
            f"全局对齐后仍有 {bad_n}/{len(stable2)} 帧残差超过 ±2ms"
            f"（残差范围 {resid_min:.2f}~{resid_max:.2f}ms）但无明显单调漂移。"
            "常见原因：丢帧导致最近邻配错（右序列缺帧时，左帧会配到相邻帧，"
            "相位差按帧周期跳变）、或打时间戳环节异常。"
        )
        action = "先跑「丢帧三层分析」确认右相机是否丢帧；再跑「全相机时间对齐矩阵」看相位差曲线形态。"

    return {
        "n_left": len(lt), "n_right": len(rt),
        "median_ms": med, "min_ms": min(stable), "max_ms": max(stable),
        "resid_min_ms": resid_min, "resid_max_ms": resid_max,
        "res_ratio": res_ratio, "res_bad_n": bad_n,
        "drift_ms": drift,
        "frame_period_ms": frame_period,
        "within_threshold": within,
        "suggested_right_offset_ms": round(-total_offset, 3),
        "shape": shape, "shape_desc": shape_desc, "action": action,
    }


def pairing_section(rc, max_gap_ms):
    """生成「为什么左右相机配不上对」详细解读 HTML。"""
    if rc is None:
        return ""
    return (
        "<div class='card'><h2>为什么左右相机配不上对（根因分析）</h2>"
        "<h3>配对机制</h3><p>极线检查需要左右相机<strong>同一瞬间</strong>的图像各一张。"
        f"算法对每个左帧在右序列中找时间戳最近的帧，差值 ≤ {max_gap_ms}ms 才记为一对；"
        f"本次实测左右时间戳系统性相差约 {abs(rc['median_ms']):.1f}ms，远超阈值，"
        f"因此 {rc['within_threshold']}/{rc['n_left']} 对满足条件，后续检测与几何验算全部无法执行"
        "（这就是 median/p95 显示「—」的原因：不是误差超标，是根本没算出来）。</p>"
        "<h3>实测相位差（应用当前偏移后）</h3>" + data_table([
            {"统计量": "相位差中位（R-L）", "值": f"{rc['median_ms']:.2f} ms"},
            {"统计量": "稳定段范围（min~max，含混叠）", "值": f"{rc['min_ms']:.2f} ~ {rc['max_ms']:.2f} ms"},
            {"统计量": "全局对齐后残差", "值": f"{rc['res_ratio']*100:.1f}% 帧 ≤±2ms"
                                                f"（异常 {rc['res_bad_n']} 帧，范围 {rc['resid_min_ms']:.2f}~{rc['resid_max_ms']:.2f} ms）"},
            {"统计量": "前半→后半漂移量", "值": f"{rc['drift_ms']:+.2f} ms"},
            {"统计量": "左相机帧周期（参考）", "值": f"{rc['frame_period_ms']:.2f} ms"},
            {"统计量": "建议 right_offset_ms", "值": f"{rc['suggested_right_offset_ms']:.3f}"},
        ]) +
        f"<h3>形态判定：{rc['shape']}</h3><p>{rc['shape_desc']}</p>"
        "<h3>不匹配的常见成因对照</h3>" + data_table([
            {"成因": "时钟基准偏移（零点不同）", "相位差形态": "恒定值（一条平线）", "能否软件修复": "能，配 offset"},
            {"成因": "时钟漂移（两时钟走速不同）", "相位差形态": "随时间单调倾斜", "能否软件修复": "不能，固定 offset 只救部分帧"},
            {"成因": "右相机丢帧", "相位差形态": "按帧周期跳变", "能否软件修复": "补帧不可行，需查丢帧根因"},
            {"成因": "真实触发不同步（硬件）", "相位差形态": "配 offset 后仍随机超标", "能否软件修复": "不能，按硬件不良处理"},
        ]) +
        f"<h3>处理路径</h3><p>{rc['action']}</p>"
        "<p>诊断点分工：<b>全相机时间对齐矩阵</b>（time_alignment）看相位差曲线与漂移趋势、给出每相机 offset；"
        "<b>RGB 同步根因判定</b>（rgb_sync）区分「时钟基准偏移」与「真实曝光异步」；"
        "<b>丢帧三层分析</b>（frame_drops）排查帧缺失导致的配对跳变。</p></div>"
    )


def main():
    parser = base_parser("epipolar", __doc__)
    parser.add_argument("--calibration", type=Path, default=None,
                        help="被评价的 device_calibration.xml（默认数据集根目录自带）")
    parser.add_argument("--capture", default=None, help="多会话数据集时指定采集目录名")
    parser.add_argument("--left-offset-ms", type=float, default=0.0,
                        help="左 RGB 时间戳偏移（时间对齐诊断的复验参数）")
    parser.add_argument("--right-offset-ms", type=float, default=0.0,
                        help="右 RGB 时间戳偏移")
    parser.add_argument("--max-time-gap-ms", type=float, default=1.0)
    parser.add_argument("--median-threshold-px", type=float, default=1.0)
    parser.add_argument("--p95-threshold-px", type=float, default=1.5)
    args = parser.parse_args()

    summary = Summary(point_id="epipolar")
    dataset = args.dataset

    cal = args.calibration or find_calibration(dataset)
    if cal is None:
        summary.error("CALIBRATION_NOT_FOUND",
                      "未找到 device_calibration.xml（--calibration 指定或放在数据集根目录）")
        summary.write(args.output)
        render_report("极线检查", summary, [], args.output)
        return summary.exit_code

    caps = ds.discover_captures(dataset)
    cap = rgb_capture(caps, args.capture)
    if cap is None:
        summary.error("RGB_STREAMS_NOT_FOUND", "未找到含 rgb-left/rgb-right 的采集会话")
        summary.write(args.output)
        render_report("极线检查", summary, [], args.output)
        return summary.exit_code

    native_out = args.output / "native"
    cmd = [
        sys.executable, str(EVAL_SCRIPT),
        "--dataset", str(cap.path),
        "--calibration", str(cal),
        "--output", str(native_out),
        "--max-time-gap-ms", str(args.max_time_gap_ms),
        "--left-offset-ms", str(args.left_offset_ms),
        "--right-offset-ms", str(args.right_offset_ms),
        "--median-threshold-px", str(args.median_threshold_px),
        "--p95-threshold-px", str(args.p95_threshold_px),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    native_summary = None
    native_file = native_out / "summary.json"
    if native_file.is_file():
        native_summary = json.loads(native_file.read_text(encoding="utf-8"))

    if native_summary is None:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-5:])
        summary.error("EPOLAR_RUN_ERROR", f"极线评估脚本未产出结果：{tail}")
        summary.write(args.output)
        render_report("极线检查", summary, [], args.output)
        return summary.exit_code

    status = native_summary.get("status", "ERROR")
    stats = native_summary.get("statistics") or {}
    required = native_summary.get("required") or {}
    diagnosis = native_summary.get("diagnosis") or {}
    pairing = native_summary.get("time_pairing") or {}

    # ── 契约映射 ──
    if status == "PASS":
        summary.status = "PASS"
        summary.message = (f"极线误差 median {stats.get('median_px')}px、p95 {stats.get('p95_px')}px，"
                           f"满足 median<{args.median_threshold_px} 且 p95<{args.p95_threshold_px}。")
    elif status == "FAIL":
        med_ex = stats.get("median_px") is not None and stats["median_px"] >= args.median_threshold_px
        p95_ex = stats.get("p95_px") is not None and stats["p95_px"] >= args.p95_threshold_px
        parts = []
        if med_ex:
            parts.append(f"median {stats['median_px']:.3f}px ≥ 阈值 {args.median_threshold_px}px")
        if p95_ex:
            parts.append(f"p95 {stats['p95_px']:.3f}px ≥ 阈值 {args.p95_threshold_px}px")
        summary.fail(
            "EPOLAR_STATS_EXCEEDED",
            "极线误差超标：" + "；".join(parts or ["统计超标"]) + f"（有效点 {stats.get('count')}）。",
            "逐点误差集合见原生详细报告 points.csv；超标点集中在运动帧时，"
            "先跑「RGB 同步根因判定」排除曝光异步，再考虑标定几何问题。",
        )
        summary.links.append({"point_id": "rgb_sync", "hint": "RGB 同步根因判定"})
    elif status == "INSUFFICIENT_DATA":
        reason = diagnosis.get("reason_code", "INSUFFICIENT_DATA")
        summary.insufficient(
            reason,
            diagnosis.get("message", "数据覆盖不足，无法形成可信判定"),
            "按诊断建议处理后重测；时间戳配对问题先看「全相机时间对齐矩阵」。",
        )
        summary.links.append({"point_id": "time_alignment", "hint": "全相机时间对齐矩阵"})
    else:
        summary.error("EPOLAR_RUN_ERROR", "极线评估脚本异常退出：" +
                      "\n".join((proc.stderr or "").strip().splitlines()[-3:]))

    summary.stats = {
        "capture": cap.path.name,
        "calibration": str(cal),
        "median_px": stats.get("median_px"), "p95_px": stats.get("p95_px"),
        "max_px": stats.get("max_px"), "valid_points": stats.get("count"),
        "evaluated_frames": native_summary.get("evaluated_frames"),
        "coverage_eligible_frames": native_summary.get("coverage_eligible_frames"),
        "paired_frames": native_summary.get("paired_frames"),
        "offset_applied_ms": {"left": args.left_offset_ms, "right": args.right_offset_ms},
    }
    if diagnosis.get("suggested_right_offset_ms") is not None:
        summary.stats["suggested_right_offset_ms"] = diagnosis["suggested_right_offset_ms"]

    # ── 报告 ──
    def fmt(v, digits=3):
        return f"{v:.{digits}f}" if isinstance(v, (int, float)) else ("—" if v is None else str(v))

    sections = []
    # 配对失败时：根因解读放在最前面
    if diagnosis.get("reason_code") == "TIMESTAMP_PAIRING_FAILED":
        rc = pairing_root_cause(cap, args.left_offset_ms, args.right_offset_ms, args.max_time_gap_ms)
        if rc:
            sections.append(pairing_section(rc, args.max_time_gap_ms))
            summary.suggestion = rc["action"]
            summary.stats["pairing_shape"] = rc["shape"]
            summary.stats["phase_drift_ms"] = round(rc["drift_ms"], 3)
            summary.stats["phase_resid_bad_frames"] = rc["res_bad_n"]

    sections += [
        "<div class='card'><h2>本次实际数据</h2>" + kv_table([
            ("采集会话", cap.path.name),
            ("标定 XML", cal.name),
            ("应用偏移（left / right）", f"{args.left_offset_ms} / {args.right_offset_ms} ms"),
            ("配对阈值", f"≤ {pairing.get('max_gap_ms', args.max_time_gap_ms)} ms"),
            ("输入帧（左 / 右）", f"{(native_summary.get('input_frames') or {}).get('left', '—')} / "
                                  f"{(native_summary.get('input_frames') or {}).get('right', '—')}"),
            ("可配对帧", native_summary.get("paired_frames", "—")),
            ("尝试检测帧", native_summary.get("evaluated_frames", "—")),
            ("有效帧（实测 / 门槛）", f"{native_summary.get('coverage_eligible_frames', '—')} / "
                                      f"{required.get('min_frames', '—')}"),
            ("总有效点（实测 / 门槛）", f"{stats.get('count', '—')} / {required.get('min_points', '—')}"),
        ]) + "</div>",
        "<div class='card'><h2>极线误差统计（原始图像像素）</h2>" + data_table([
            {"统计量": "median", "实测 px": fmt(stats.get("median_px")),
             "阈值 px": f"< {args.median_threshold_px}",
             "单项结果": ("符合" if isinstance(stats.get("median_px"), float)
                          and stats["median_px"] < args.median_threshold_px else "不符合")},
            {"统计量": "p95", "实测 px": fmt(stats.get("p95_px")),
             "阈值 px": f"< {args.p95_threshold_px}",
             "单项结果": ("符合" if isinstance(stats.get("p95_px"), float)
                          and stats["p95_px"] < args.p95_threshold_px else "不符合")},
            {"统计量": "max（仅记录）", "实测 px": fmt(stats.get("max_px")),
             "阈值 px": "—", "单项结果": "—"},
        ]) + "<p>一阶对称点到畸变极线曲线距离。FAIL 不能单独归因为标定错误：曝光异步、"
        "运动模糊、误匹配也会增大误差。</p></div>",
    ]
    if diagnosis:
        sections.append(
            "<div class='card'><h2>失败原因诊断</h2>" + data_table([
                {"项": "reason_code", "值": diagnosis.get("reason_code", "—")},
                {"项": "诊断", "值": diagnosis.get("message", "—")},
                {"项": "实测相位差中位", "值": (f"{diagnosis['timestamp_gap_median_ms']:.2f} ms"
                                            if diagnosis.get("timestamp_gap_median_ms") is not None else "—")},
                {"项": "建议 right_offset_ms", "值": diagnosis.get("suggested_right_offset_ms", "—")},
            ]) + "</div>")
    sections.append(
        "<div class='card'><h2>原生详细报告（完整证据）</h2>"
        "<p><a href='native/report.html'>打开原生详细报告</a> — 含逐帧结果、逐点误差集合 points.csv、"
        "误差 CDF 分布、标定板检测与极线可视化图、板检测审计 board_detection.json。</p>"
        "<ul><li><a href='native/points.csv'>points.csv</a> — 逐点误差集合</li>"
        "<li><a href='native/frames.csv'>frames.csv</a> — 逐帧结果</li>"
        "<li><a href='native/summary.json'>summary.json</a> — 完整原生 JSON</li></ul></div>")
    summary.write(args.output)
    render_report("极线检查", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
