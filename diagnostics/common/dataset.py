#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据集访问层：qvrdataset 结构发现、MetaInfo 解析、Sensors 解析。

qvrdataset 真实结构（实测）：
  <dataset_root>/                     # 可能直接是一个采集，或包含多个采集目录
    21522823480.log/                  # 一次采集会话（*.log 目录）
      Camera4/MetaInfo.xml + 图像文件 # 一路或打包多路相机
      Sensors/accelerometer_0.xml     # IMU 原始数据
      qvr/misc.txt                    # 采集环境信息
      ID.txt                          # 设备标识

MetaInfo.xml：
  <Sequence>
    <CameraInfo width height name ...>
      <Camera sensor= name= width height .../>   # 可能多个 → 水平打包，按宽度做 ROI 切分
    </CameraInfo>
    <Frameset>
      <Frame filename= timestamp= nFrame= exposureNs= isoGain=
             rollingShutterSkewNs= .../>
    </Frameset>
  </Sequence>

Sensors/*.xml：
  <Sequence><Dataset>
    <Data x= y= z= timestamp= index=/>
  </Dataset></Sequence>
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

IMG_EXTS = (".pgm", ".png", ".jpg", ".jpeg", ".bmp")


@dataclass
class FrameRec:
    timestamp: int            # ns
    nframe: int               # 硬件帧序号（传感器/采集器层计数器）
    filename: str
    exposure_ns: int = 0
    iso_gain: int = 0
    rs_skew_ns: int = 0       # rolling shutter skew（本批设备确认为全局快门，仅记录）


@dataclass
class Stream:
    """一路逻辑相机（打包流按 ROI 切分后的单路）。"""
    name: str                 # 逻辑相机名：rgb-left / trackingA / ...
    cam_dir: Path             # 图像所在目录（CameraX）
    meta: Path                # MetaInfo.xml
    roi: Tuple[int, int, int, int]          # (x, y, w, h) 打包流中的 ROI
    image_size: Tuple[int, int]             # 整幅打包图尺寸
    frames: List[FrameRec] = field(default_factory=list)


@dataclass
class SensorStream:
    kind: str                 # accelerometer / gyroscope / magnetometer
    path: Path
    samples: List[Tuple[int, float, float, float]] = field(default_factory=list)  # ts, x, y, z


@dataclass
class Capture:
    """一次采集会话。"""
    path: Path
    streams: Dict[str, Stream] = field(default_factory=dict)
    sensors: Dict[str, SensorStream] = field(default_factory=dict)
    misc: Dict[str, str] = field(default_factory=dict)
    device_id: Optional[str] = None


def _parse_meta(meta: Path) -> List[Stream]:
    """解析一个 MetaInfo.xml，按 Camera 声明切分出逻辑相机流（支持水平打包）。"""
    root = ET.parse(meta).getroot()
    info = root.find("CameraInfo")
    if info is None:
        return []
    width, height = int(info.get("width")), int(info.get("height"))
    cameras = list(info.findall("Camera"))
    frames = sorted(
        (
            FrameRec(
                timestamp=int(f.get("timestamp")),
                nframe=int(f.get("nFrame", "-1")),
                filename=f.get("filename"),
                exposure_ns=int(f.get("exposureNs", "0")),
                iso_gain=int(f.get("isoGain", "0")),
                rs_skew_ns=int(f.get("rollingShutterSkewNs", "0")),
            )
            for f in root.iter("Frame")
        ),
        key=lambda fr: fr.timestamp,
    )
    streams = []
    x = 0
    for cam in cameras:
        name = cam.get("name")
        w, h = int(cam.get("width")), int(cam.get("height"))
        streams.append(Stream(
            name=name, cam_dir=meta.parent, meta=meta,
            roi=(x, 0, w, h), image_size=(width, height),
            frames=list(frames),
        ))
        x += w
    return streams


def _parse_sensor(path: Path) -> SensorStream:
    kind = path.stem.split("_")[0]
    samples = []
    for m in re.finditer(
        r"<Data\s+x='([^']+)'\s+y='([^']+)'\s+z='([^']+)'\s+timestamp='(\d+)'",
        path.read_text(encoding="utf-8", errors="replace"),
    ):
        samples.append((int(m.group(4)), float(m.group(1)), float(m.group(2)), float(m.group(3))))
    samples.sort(key=lambda s: s[0])
    return SensorStream(kind=kind, path=path, samples=samples)


def _is_capture_dir(d: Path) -> bool:
    return d.is_dir() and any(d.glob("Camera*/MetaInfo.xml"))


def _load_capture(d: Path) -> Capture:
    cap = Capture(path=d)
    for meta in sorted(d.glob("Camera*/MetaInfo.xml")):
        for s in _parse_meta(meta):
            cap.streams[s.name] = s
    sensors_dir = d / "Sensors"
    if sensors_dir.is_dir():
        for f in sorted(sensors_dir.glob("*.xml")):
            ss = _parse_sensor(f)
            key = f.stem  # accelerometer_0 等
            cap.sensors[key] = ss
    misc_file = d / "qvr" / "misc.txt"
    if misc_file.is_file():
        for line in misc_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                cap.misc[k.strip()] = v.strip()
    id_file = d / "ID.txt"
    if id_file.is_file():
        cap.device_id = id_file.read_text(encoding="utf-8", errors="replace").strip() or None
    return cap


def discover_captures(dataset_root: Path) -> List[Capture]:
    """识别数据集根目录，返回全部采集会话。

    支持三种布局：
      1. 根目录本身是单次采集（含 Camera*/MetaInfo.xml）
      2. 根目录含多个 *.log 采集子目录（qvrdataset 拉取形态）
      3. 根目录含 qvrdataset/ 中间层（设备结果目录形态）
    """
    root = Path(dataset_root)
    if _is_capture_dir(root):
        return [_load_capture(root)]
    caps = []
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and _is_capture_dir(sub):
            caps.append(_load_capture(sub))
    nested = root / "qvrdataset"
    if not caps and nested.is_dir():
        for sub in sorted(nested.iterdir()):
            if sub.is_dir() and _is_capture_dir(sub):
                caps.append(_load_capture(sub))
    return caps


def detect_dataset_type(dataset_root: Path) -> str:
    """数据集类型识别：qvr_capture / qvr_dataset / e2_raw / wrist_raw / unknown。"""
    root = Path(dataset_root)
    if discover_captures(root):
        return "qvr_dataset"
    # EGO/wrist 原始数据集：SD 卡视频形态（第二期完整支持，这里仅识别）
    if any(root.glob("**/*.mp4")) or any(root.glob("**/*.avi")) or any(root.glob("**/*.mov")):
        if (root / "wrist").exists() or any(root.glob("**/sensor_time*.csv")):
            return "wrist_raw"
        return "e2_raw"
    return "unknown"


def rgb_streams(cap: Capture) -> Tuple[Optional[Stream], Optional[Stream]]:
    """返回 (rgb-left, rgb-right) 流。"""
    left = right = None
    for name, s in cap.streams.items():
        low = name.lower()
        if "rgb" in low or "color" in low:
            if "left" in low:
                left = s
            elif "right" in low:
                right = s
    return left, right
