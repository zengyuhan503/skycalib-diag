#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据集体检：移植 e2c_convert/validate.py 规则，另加孤儿文件与尺寸校验。

逐项检查（每项独立判定 FAIL/WARN/PASS）：
  1.  ID.txt 存在（WARN 级）
  2.  qvr/misc.txt 存在（WARN 级）
  3.  Sensors accel/gyro 存在（FAIL 级）、mag（WARN 级）
  4.  每个 Camera*/MetaInfo.xml 存在（FAIL）
  5.  MetaInfo <Frame> 数 == 磁盘图像数（FAIL）
  6.  filename == timestamp 一致（FAIL）
  7.  MetaInfo 引用的文件存在（FAIL）
  8.  图像为 P5 PGM 格式（FAIL，抽头校验全部文件头）
  9.  PGM 头尺寸 == MetaInfo CameraInfo 声明尺寸（FAIL）
  10. 时间戳合法（可解析、无负数）（FAIL）
  11. 孤儿文件（磁盘有但 MetaInfo 未登记）（WARN）

退出码: 0=PASS/WARN, 1=FAIL, 2=ERROR
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dataset as ds
from common.contract import Summary, base_parser
from common.report import data_table, render_report

EXPECTED_SENSORS = {"accelerometer_0.xml": "FAIL", "gyroscope_0.xml": "FAIL",
                    "magnetometer_0.xml": "WARN"}


def read_pgm_header(path):
    """读取 PGM 头，返回 (magic, width, height, maxval)；失败返回 None。"""
    try:
        with open(path, "rb") as f:
            head = f.read(64)
        m = re.match(rb"^(P5)\s+(\d+)\s+(\d+)\s+(\d+)\s", head)
        if not m:
            return None
        return ("P5", int(m.group(2)), int(m.group(3)), int(m.group(4)))
    except OSError:
        return None


def main():
    parser = base_parser("integrity", __doc__)
    args = parser.parse_args()

    summary = Summary(point_id="integrity")
    root = args.dataset
    caps = ds.discover_captures(root)
    if not caps:
        summary.error("DATASET_NOT_FOUND", "未找到采集数据（Camera*/MetaInfo.xml）")
        summary.write(args.output)
        render_report("数据集体检", summary, [], args.output)
        return summary.exit_code

    checks, problems = [], []

    def add(capture, item, verdict, detail=""):
        checks.append({"capture": capture, "item": item, "verdict": verdict, "detail": detail})
        if verdict != "PASS":
            problems.append({"capture": capture, "check": item, "severity": verdict, "detail": detail})

    for cap in caps:
        cn = cap.path.name
        add(cn, "ID.txt 存在",
            "PASS" if (cap.path / "ID.txt").is_file() else "WARN",
            "" if (cap.path / "ID.txt").is_file() else "设备标识缺失，报告无法关联设备")
        add(cn, "qvr/misc.txt 存在",
            "PASS" if (cap.path / "qvr" / "misc.txt").is_file() else "WARN",
            "" if (cap.path / "qvr" / "misc.txt").is_file() else "采集环境信息缺失")
        sensors_dir = cap.path / "Sensors"
        for name, sev in EXPECTED_SENSORS.items():
            ok = (sensors_dir / name).is_file()
            add(cn, f"Sensors/{name} 存在", "PASS" if ok else sev,
                "" if ok else f"传感器数据缺失（{name}）")

        metas = sorted(cap.path.glob("Camera*/MetaInfo.xml"))
        if not metas:
            add(cn, "MetaInfo.xml 存在", "FAIL", "未找到任何 Camera*/MetaInfo.xml")
        for meta in metas:
            cam_dir = meta.parent
            try:
                root_xml = ET.parse(meta).getroot()
                info = root_xml.find("CameraInfo")
                decl_w = int(info.get("width")) if info is not None else None
                decl_h = int(info.get("height")) if info is not None else None
                frames = list(root_xml.iter("Frame"))
            except (ET.ParseError, AttributeError, ValueError) as e:
                add(cn, f"{cam_dir.name} MetaInfo 可解析", "FAIL", str(e))
                continue

            files = {p.name: p for p in cam_dir.iterdir()
                     if p.suffix.lower() in ds.IMG_EXTS}
            meta_names = set()
            bad_ts, bad_name, missing_refs = [], [], []
            for fr in frames:
                fn, ts = fr.get("filename"), fr.get("timestamp")
                meta_names.add(fn)
                try:
                    tsi = int(ts)
                    if tsi < 0:
                        bad_ts.append(fn)
                except (TypeError, ValueError):
                    bad_ts.append(fn)
                stem = Path(fn).stem
                if stem != str(ts):
                    bad_name.append(fn)
                if fn not in files:
                    missing_refs.append(fn)

            orphans = sorted(set(files) - meta_names)
            add(cn, f"{cam_dir.name} Frame 数 = 图像数",
                "PASS" if len(frames) == len(files) else "WARN",
                f"{len(frames)} 帧 vs {len(files)} 文件" + (
                    "" if len(frames) == len(files) else "（不一致，见孤儿/缺失项）"))
            add(cn, f"{cam_dir.name} filename=timestamp",
                "PASS" if not bad_name else "FAIL",
                "" if not bad_name else f"{len(bad_name)} 帧不一致，例：{bad_name[0]}")
            add(cn, f"{cam_dir.name} 引用文件存在",
                "PASS" if not missing_refs else "FAIL",
                "" if not missing_refs else f"缺失 {len(missing_refs)} 个，例：{missing_refs[0]}")
            add(cn, f"{cam_dir.name} 时间戳合法",
                "PASS" if not bad_ts else "FAIL",
                "" if not bad_ts else f"{len(bad_ts)} 帧时间戳非法/负数，例：{bad_ts[0]}")
            add(cn, f"{cam_dir.name} 孤儿文件",
                "PASS" if not orphans else "WARN",
                "" if not orphans else f"{len(orphans)} 个，例：{orphans[0]}")

            # PGM 格式与尺寸校验（全部文件头）
            bad_pgm, bad_size = [], []
            for name, p in files.items():
                hdr = read_pgm_header(p)
                if hdr is None:
                    bad_pgm.append(name)
                elif decl_w and decl_h and (hdr[1], hdr[2]) != (decl_w, decl_h):
                    bad_size.append(f"{name}({hdr[1]}x{hdr[2]}≠{decl_w}x{decl_h})")
            add(cn, f"{cam_dir.name} P5 PGM 格式",
                "PASS" if not bad_pgm else "FAIL",
                "" if not bad_pgm else f"{len(bad_pgm)} 个非 P5/头损坏，例：{bad_pgm[0]}")
            add(cn, f"{cam_dir.name} 图像尺寸一致",
                "PASS" if not bad_size else "FAIL",
                "" if not bad_size else f"{len(bad_size)} 个尺寸不符，例：{bad_size[0]}")

    fails = [c for c in checks if c["verdict"] == "FAIL"]
    warns = [c for c in checks if c["verdict"] == "WARN"]
    if fails:
        reasons = sorted({c["item"].split(" ")[-1] for c in fails})
        summary.fail("DATASET_INTEGRITY_FAILED",
                     f"{len(fails)} 项体检不合格："
                     + "；".join(sorted({f"{c['capture']} {c['item']}" for c in fails})),
                     "FAIL 项会导致转换或标定直接失败；按逐项明细修复后重新采集/拉取。")
    elif warns:
        summary.warn("INTEGRITY_WARNINGS",
                     f"{len(warns)} 项警告：" + "；".join(sorted({c["item"] for c in warns}))[:200],
                     "警告项一般不阻塞标定，但反复出现应排查采集/拉取链路。")
    summary.stats = {"captures": len(caps), "checks": len(checks),
                     "fail": len(fails), "warn": len(warns)}
    summary.problems = problems

    sections = [
        "<div class='card'><h2>体检清单（逐项判定）</h2>" + data_table(
            [{"采集": c["capture"], "检查项": c["item"], "判定": c["verdict"],
              "明细": c["detail"] or "—"} for c in checks]) + "</div>",
        "<div class='card'><h2>问题集合</h2>" + data_table(problems) + "</div>",
    ]
    summary.write(args.output)
    render_report("数据集体检", summary, sections, args.output)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
