#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E2 视频数据集诊断：针对 e2_raw（SD 卡 e2calibdataset）形态的全链路预检。

数据集形态：
  <root>/Camera0/metainfo.csv + video.mp4 （可能多路 CameraN）
  <root>/Sensors/accel.csv gyro.csv [mag.csv]

检查项（与 e2calib_converter 的读取/预检逻辑及退出码对齐；父码 P08「转换失败」的细分定位）：
  P16 文件完整性      每路相机的 metainfo.csv / video.mp4、Sensors 的 accel/gyro csv
  P09 metainfo 表头   必需列：pts_us(exp_end) / exposure_start_utc_ns / exposure_duration_ns / gain
  P18 ffmpeg 环境     ffmpeg / ffprobe 可用（视频抽帧前置）
  P17 视频完整性      ffprobe 实测帧数 vs metainfo 行数（截断/损坏定位）
  P14 IMU 断层        accel/gyro 采样间隔 >500ms（对应转换退出码 4）
  P15 开头静止段      开头 4s 陀螺移动样本占比 >5%（对应退出码 5）
  M100 时钟域重叠     相机曝光时间戳与 IMU 时间戳范围重叠（对应退出码 3）
  M110 负时间戳       相机/IMU 时间戳负值

退出码: 0=PASS/WARN, 1=FAIL, 2=INSUFFICIENT_DATA/ERROR
"""
import csv
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.contract import Summary, base_parser
from common.report import data_table, kv_table, render_report

REQUIRED_COLUMNS = ["pts_us(exp_end)", "exposure_start_utc_ns", "exposure_duration_ns", "gain"]
IMU_GAP_THRESHOLD_NS = 500_000_000
STILL_WINDOW_S = 4.0
GYRO_MOVE_THRESHOLD = 0.1
MOVE_FRACTION_LIMIT = 0.05
SENSOR_FILES = {"accel.csv": "加速度计", "gyro.csv": "陀螺仪", "mag.csv": "磁力计"}


def read_sensor_csv(path: Path):
    """与 e2c_convert.sensors.read_sensor_csv 同规则：容忍表头/截断行。"""
    samples = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or not row[0].strip():
                continue
            ts_part = row[0].strip().split(".")[0]
            if not ts_part.lstrip("-").isdigit():
                continue
            if len(row) < 4:
                continue
            try:
                samples.append((int(ts_part), float(row[1]), float(row[2]), float(row[3])))
            except (ValueError, IndexError):
                continue
    return samples


def probe_frame_count(video: Path):
    """返回 (ok, nb_frames 或 None, 诊断详情)。

    两级探测：先 -count_frames 实测解码帧数；输出 N/A（裸流/封装异常）时
    退回 -show_entries 拿容器索引帧数与编码信息，并用 ffmpeg 空解码抓错误原文。
    """
    cmd = ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
           "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", str(video)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=600)
    except Exception as e:
        return False, None, str(e)
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        return False, None, err.splitlines()[0] if err else f"ffprobe 退出码 {proc.returncode}"
    try:
        return True, int(proc.stdout.strip()), ""
    except ValueError:
        pass
    # N/A：退回容器索引 + 流信息
    info = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height,nb_frames,duration",
         "-of", "json", str(video)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    try:
        import json as _json
        st = (_json.loads(info.stdout).get("streams") or [{}])[0]
    except Exception:
        st = {}
    desc = (f"编码 {st.get('codec_name', '?')} {st.get('width', '?')}x{st.get('height', '?')}，"
            f"容器索引帧数 {st.get('nb_frames', 'N/A')}，时长 {st.get('duration', 'N/A')}s")
    if str(st.get("nb_frames", "")).isdigit():
        return True, int(st["nb_frames"]), f"（注意：来自容器索引，未实测解码；{desc}）"
    # 索引也没有：ffmpeg 空解码抓错误原文
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "null", "-"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace",
                         timeout=600)
    derr = (dec.stderr or "").strip().splitlines()
    detail = desc + (f"；解码错误：{derr[0][:150]}" if derr else "；空解码无错误输出")
    return False, None, detail


def main():
    parser = base_parser("e2_video", __doc__)
    parser.add_argument("--skip-video-probe", action="store_true",
                        help="跳过 ffprobe 实测帧数（大视频较慢）")
    args = parser.parse_args()
    summary = Summary(point_id="e2_video")

    root = args.dataset

    def cam_dirs_of(d: Path):
        return sorted(p for p in d.iterdir()
                      if p.is_dir() and re.match(r"Camera\d+", p.name)) if d.is_dir() else []

    # 多级形态兼容（最多下钻 3 层）：
    #   clip_001/CameraN            直接选 clip
    #   e2calibdataset/clip_001     选 e2calibdataset
    #   raw_xxx/e2calibdataset/clip_001  选拉取结果目录
    def find_clips(d: Path, prefix: str = "", depth: int = 0):
        cams = cam_dirs_of(d)
        if cams:
            return [(prefix + d.name, d, cams)]
        if depth >= 3 or not d.is_dir():
            return []
        out = []
        for sub in sorted(d.iterdir()):
            if sub.is_dir():
                out.extend(find_clips(sub, prefix + d.name + "/" if prefix or depth else "", depth + 1))
        return out

    clips = find_clips(root)
    if not clips:
        summary.error("DATASET_NOT_FOUND",
                      "未找到 CameraN 目录；本诊断点面向 e2_raw（SD 卡视频形态）数据集，"
                      "可选 clip 目录（含 Camera0/Camera1/Sensors）、e2calibdataset 目录或 raw_xxx 拉取结果目录")
        summary.write(args.output)
        render_report("E2 视频数据集诊断", summary, [], args.output)
        return summary.exit_code

    problems = []
    rows = []

    def issue(code, cam, check, detail, suggestion=""):
        problems.append({"code": code, "camera": cam, "check": check, "detail": detail})
        rows.append({"检查项": f"{check}（{cam}）", "判定": "FAIL",
                     "详情": f"[{code}] {detail}"})

    # ── P18 ffmpeg 环境（视频类检查的硬前置）──
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    ffprobe_ok = shutil.which("ffprobe") is not None
    rows.append({"检查项": "ffmpeg/ffprobe 环境", "判定": "PASS" if (ffmpeg_ok and ffprobe_ok) else "FAIL",
                 "详情": "可用" if (ffmpeg_ok and ffprobe_ok) else
                         "[P18] ffmpeg/ffprobe 未安装或不在 PATH（视频抽帧/探测将失败）"})
    if not ffprobe_ok:
        issue("P18", "-", "ffmpeg 环境", "ffprobe 不可用，视频完整性无法检查")

    for clip_name, clip_path, cam_dirs in clips:
        # ── 相机逐路：文件完整性 + metainfo 表头 + 视频完整性 ──
        cam_ts_ranges = {}
        for cam in cam_dirs:
            cname = f"{clip_name}/{cam.name}" if len(clips) > 1 else cam.name
            meta_csv = cam / "metainfo.csv"
            video = cam / "video.mp4"
            if not meta_csv.is_file():
                issue("P16", cname, "文件完整性", "缺少 metainfo.csv")
                continue
            if not video.is_file():
                issue("P16", cname, "文件完整性", "缺少 video.mp4")
                continue

            # P09 表头 + 行数 + 时间戳
            # utf-8-sig：容忍 BOM（BOM 会让首列变成 ﻿pts_us(exp_end)）
            with open(meta_csv, newline="", encoding="utf-8-sig", errors="replace") as f:
                reader = csv.DictReader(f)
                header = reader.fieldnames or []
                missing_cols = [c for c in REQUIRED_COLUMNS if c not in header]
                if missing_cols:
                    # 采集证据：文件大小 + 首两行原文 + 分隔符形态，便于定位实际表头
                    raw = meta_csv.read_text(encoding="utf-8-sig", errors="replace")
                    preview = raw.splitlines()[:2]
                    evidence = (f"文件 {meta_csv.stat().st_size} 字节；首行：{preview[0][:150] if preview else '（空文件）'}"
                                + (f"；第二行：{preview[1][:80]}" if len(preview) > 1 else ""))
                    issue("P09", cname, "metainfo 表头",
                          f"缺少必需列 {missing_cols}（识别到 {len(header)} 列）。{evidence}",
                          "通常是固件升级改了列名，或文件为空/非逗号分隔，需与转换器核对")
                    n_rows, ts_min, ts_max, neg_ts = 0, None, None, 0
                else:
                    n_rows, ts_min, ts_max, neg_ts = 0, None, None, 0
                    for r in reader:
                        try:
                            ts = int(r["exposure_start_utc_ns"])
                        except (TypeError, ValueError):
                            continue  # 转换器同样容忍截断行
                        n_rows += 1
                        ts_min = ts if ts_min is None else min(ts_min, ts)
                        ts_max = ts if ts_max is None else max(ts_max, ts)
                        if ts < 0:
                            neg_ts += 1
                    if neg_ts:
                        issue("M110", cname, "负时间戳", f"{neg_ts} 行曝光时间戳为负")
                    if n_rows:
                        cam_ts_ranges[cname] = (ts_min, ts_max)
                        rows.append({"检查项": f"metainfo 行数（{cname}）", "判定": "PASS",
                                     "详情": f"{n_rows} 行，时间戳范围 {(ts_max - ts_min) / 1e9:.1f}s"})

            # P17 视频完整性
            if not args.skip_video_probe and ffprobe_ok:
                ok, n_frames, err = probe_frame_count(video)
                if not ok:
                    issue("P17", cname, "视频完整性", f"ffprobe 解码失败：{err}",
                          "与设备原始 video.mp4 比对 md5，确认拉取完整；检查 SD 卡")
                elif n_rows:
                    if n_frames < n_rows:
                        issue("P17", cname, "视频完整性",
                              f"实测帧数 {n_frames} < metainfo 行数 {n_rows}（缺 {n_rows - n_frames} 帧，"
                              "视频中途截断/损坏）",
                              "与设备原始文件比对 md5；重新拉取或重新采集")
                    else:
                        rows.append({"检查项": f"视频帧数（{cname}）", "判定": "PASS",
                                     "详情": f"实测 {n_frames} 帧 ≥ metainfo {n_rows} 行"})

        # ── IMU：文件存在 + P14 断层 + P15 静止段 ──
        sensors = {}
        sensors_dir = clip_path / "Sensors"
        for fname, cname in SENSOR_FILES.items():
            p = sensors_dir / fname
            if p.is_file():
                samples = read_sensor_csv(p)
                sensors[fname] = samples
                if not samples and fname != "mag.csv":
                    issue("P12", clip_name, "IMU 数据", f"{cname}（{fname}）无有效样本")
            elif fname != "mag.csv":
                issue("P16", clip_name, "文件完整性", f"Sensors/{fname}（{cname}）缺失")

        for fname in ("accel.csv", "gyro.csv"):
            samples = sensors.get(fname) or []
            gaps = [(samples[i - 1][0], samples[i][0], samples[i][0] - samples[i - 1][0])
                    for i in range(1, len(samples))
                    if samples[i][0] - samples[i - 1][0] > IMU_GAP_THRESHOLD_NS]
            if gaps:
                first = gaps[0]
                issue("P14", clip_name, "IMU 断层",
                      f"{fname} 存在 {len(gaps)} 处 >500ms 断层，首处 {first[2] / 1e6:.0f}ms"
                      f"（t={first[0]}）；转换器将以退出码 4 拒绝",
                      "重新采集，确保采集过程不断电/不插拔 SD 卡；检查 datalogger 是否异常退出")
            elif samples:
                rows.append({"检查项": f"IMU 断层（{fname}）", "判定": "PASS",
                             "详情": f"{len(samples)} 样本，无 >500ms 断层"})

        gyro = sensors.get("gyro.csv") or []
        if len(gyro) > 10:
            t0 = gyro[0][0]
            win = [s for s in gyro if s[0] <= t0 + int(STILL_WINDOW_S * 1e9)]
            if len(win) >= 10:
                moving = sum(1 for s in win
                             if math.sqrt(s[1] ** 2 + s[2] ** 2 + s[3] ** 2) > GYRO_MOVE_THRESHOLD)
                frac = moving / len(win)
                if frac > MOVE_FRACTION_LIMIT:
                    issue("P15", clip_name, "开头静止段",
                          f"开头 4s 内 {moving}/{len(win)}（{frac * 100:.0f}%）陀螺样本在动；"
                          "转换器将以退出码 5 拒绝",
                          "重新采集：开始后保持设备完全静止 ≥4s 再运动")
                else:
                    rows.append({"检查项": "开头静止段", "判定": "PASS",
                                 "详情": f"{clip_name}：移动样本 {frac * 100:.1f}% ≤5%"})

        # ── M100 时钟域重叠（转换退出码 3）──
        imu_all = [s[0] for ss in sensors.values() for s in ss]
        if cam_ts_ranges and imu_all:
            imu_min, imu_max = min(imu_all), max(imu_all)
            for cname, (tmin, tmax) in cam_ts_ranges.items():
                overlap = min(tmax, imu_max) - max(tmin, imu_min)
                if overlap <= 0:
                    issue("M100", cname, "时钟域重叠",
                          f"相机曝光区间 [{tmin}, {tmax}] 与 IMU 区间 [{imu_min}, {imu_max}] 不重叠；"
                          "转换器将以退出码 3 拒绝",
                          "相机与 IMU 不在同一时钟域，检查 datalogger 打时基准")
                else:
                    rows.append({"检查项": f"时钟域重叠（{cname}）", "判定": "PASS",
                                 "详情": f"重叠 {overlap / 1e9:.1f}s"})

    # ── 汇总 ──
    if problems:
        codes = sorted({p["code"] for p in problems})
        summary.fail("E2_DATASET_REJECTED",
                     f"E2 数据集存在 {len(problems)} 项问题（{ '、'.join(codes) }），"
                     "转换/标定会在对应环节失败：" + problems[0]["detail"][:120] + "……",
                     "按错误码逐项处理；P18 环境类问题先跑「运行环境自检」。")
        if any(p["code"] == "P18" for p in problems):
            summary.links.append({"point_id": "env_check", "hint": "运行环境自检"})
    else:
        summary.message = (f"{len(clips)} 个采集片段、{sum(len(cds) for _, _, cds in clips)} 路相机的 metainfo/视频/IMU 全部通过预检"
                           "（文件完整、表头匹配、无断层、开头静止、时钟域重叠）。")

    summary.stats = {
        "cameras": [c.name for _, _, cds in clips for c in cds],
        "problems_count": len(problems),
        "related_codes": sorted({p["code"] for p in problems}),
    }
    summary.problems = problems

    sections = [
        "<div class='card'><h2>数据集概况</h2>" + kv_table([
            ("clip 与相机", "；".join(f"{n}: " + "、".join(c.name for c in cds) for n, _, cds in clips)),
            ("视频探测", "已跳过" if args.skip_video_probe else ("已执行" if ffprobe_ok else "ffprobe 不可用")),
            ("问题数", len(problems)),
        ]) + "</div>",
        "<div class='card'><h2>检查明细</h2>" + data_table(rows) +
        "<p>与 e2calib_to_xrcalib 转换器同规则：断层 &gt;500ms → 退出码 4；开头非静止 → 5；"
        "时钟域不重叠 → 3。视频实测帧数 &lt; metainfo 行数即 P17 截断。</p></div>",
    ]
    summary.write(args.output)
    render_report("E2 视频数据集诊断", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
