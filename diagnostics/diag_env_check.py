#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行环境自检：Python / numpy / opencv / ffmpeg / ffprobe / 磁盘空间。

不依赖数据集内容（--dataset 仅用于定位磁盘分区），可在任何数据集类型上运行。

覆盖错误码：
  P18 视频解码环境异常（ffmpeg/ffprobe 未安装、版本过低）
  X03 Python 运行环境未找到
  X01 磁盘空间不足（工作目录所在分区）

退出码: 0=PASS/WARN, 1=FAIL, 2=ERROR
"""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.contract import Summary, base_parser
from common.report import data_table, render_report

MIN_FFMPEG_MAJOR = 4
MIN_DISK_GB = 5.0


def probe_version(cmd, args=("-version",)):
    """返回 (ok, version_line, detail)。"""
    exe = shutil.which(cmd)
    if not exe:
        return False, None, f"未在 PATH 中找到 {cmd}"
    try:
        proc = subprocess.run([exe, *args], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=15)
        line = (proc.stdout or proc.stderr or "").strip().splitlines()
        return proc.returncode == 0, (line[0] if line else ""), exe
    except Exception as e:
        return False, None, f"{cmd} 执行失败: {e}"


def main():
    parser = base_parser("env_check", __doc__)
    args = parser.parse_args()
    summary = Summary(point_id="env_check")
    rows = []
    fail_codes = []

    def add(item, ok, detail, code=None, warn_only=False):
        rows.append({"检查项": item, "结果": "PASS" if ok else ("WARN" if warn_only else "FAIL"),
                     "详情": detail})
        if not ok and not warn_only and code:
            fail_codes.append(code)

    # Python
    v = sys.version_info
    add("Python 解释器", v >= (3, 10), f"{sys.executable}（{v.major}.{v.minor}.{v.micro}，要求 ≥3.10）", "X03")

    # numpy / cv2
    try:
        import numpy as np
        add("numpy", True, f"版本 {np.__version__}")
    except ImportError:
        add("numpy", False, "未安装：pip install numpy", "X03")
    try:
        import cv2
        add("opencv-python（cv2）", True, f"版本 {cv2.__version__}（image_quality / board_coverage / epipolar 依赖）")
    except ImportError:
        add("opencv-python（cv2）", False, "未安装：pip install opencv-python-headless", "X03")

    # ffmpeg / ffprobe（E2 视频诊断依赖）
    for cmd in ("ffmpeg", "ffprobe"):
        ok, line, detail = probe_version(cmd)
        code = "P18"
        if ok and line:
            import re
            m = re.search(r"version\s+(?:n)?(\d+)", line)
            if m and int(m.group(1)) < MIN_FFMPEG_MAJOR:
                ok = False
                detail = f"{line}（版本过低，要求 ≥{MIN_FFMPEG_MAJOR}）"
        add(f"{cmd}（视频解码）", ok, line if ok else detail, code)

    # 磁盘空间（输出目录所在分区）
    try:
        usage = shutil.disk_usage(str(args.output.resolve().anchor or "/"))
        free_gb = usage.free / 1e9
        add("磁盘可用空间", free_gb >= MIN_DISK_GB,
            f"{free_gb:.1f} GB（要求 ≥{MIN_DISK_GB:.0f} GB）", "X01")
    except Exception as e:
        add("磁盘可用空间", True, f"无法检测（{e}）", warn_only=True)

    if fail_codes:
        codes = "、".join(dict.fromkeys(fail_codes))
        summary.fail("ENV_NOT_READY",
                     f"运行环境存在 {len(fail_codes)} 项不满足（关联错误码 {codes}），详见下表。",
                     "按表格逐项修复：Python/numpy/cv2 用 pip 安装；ffmpeg 需安装并加入 PATH "
                     "（which ffmpeg 验证，P18）；磁盘不足请清理（X01）。")
    else:
        summary.message = "Python、图像/视频解码依赖与磁盘空间均满足要求。"

    summary.stats = {"failed_checks": len(fail_codes),
                     "related_codes": sorted(set(fail_codes))}
    sections = ["<div class='card'><h2>环境检查项</h2>" + data_table(rows) +
                "<p>ffmpeg/ffprobe 是 E2 视频完整性诊断（P17/P18）的前置依赖；"
                "cv2 是图像质量、标定板覆盖、极线检查的前置依赖。</p></div>"]
    summary.write(args.output)
    render_report("运行环境自检", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
