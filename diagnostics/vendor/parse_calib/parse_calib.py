#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VQ920 XR 设备标定结果解析脚本
解析 device_calibration.xml 和 Calib.log，输出结构化标定报告

退出码约定（供外部脚本/产线判断）：
- 0: 正常（报告生成成功，且总评为 PASS）
- 2: 不正常（报告生成成功，但存在多项失败）
- 20: 不正常（内参 RMS 超阈值）
- 21: 不正常（Full-Extrinsics+Intrinsics-Extrinsics RMS 超阈值）
- 22: 不正常（联合标定 RMS 超阈值）
- 23: 不正常（加速度计 bias 超阈值）
- 24: 不正常（陀螺仪 bias 超阈值）
- 25: 不正常（缺少 IMUNoise 节点）
- 26: 不正常（IMUNoise 缺少必填字段）
- 27: 不正常（检测率低于合格阈值）
- 28: 不正常（RGB 双目基线距离超阈值）
- 29: 不正常（RGB 双目基线分量超阈值）
- 30: 不正常（RGB 双目角度超阈值）
- 31: 不正常（联合标定第一阶段 RSPrior RMS 超阈值）
- 32: 不正常（同组相机焦距一致性超阈值）
- 10: 输入目录不存在
- 11: 缺少 device_calibration.xml
- 12: 缺少 Calib.log
- 13: XML 解析失败
- 14: Log 解析失败
- 15: 报告写入失败
- 19: 其他未分类执行错误
"""

import xml.etree.ElementTree as ET
import re
import math
import os
import sys
import argparse


# ────────────────────────────── 阈值配置 ──────────────────────────────
THRESHOLDS = {
    "intrinsic_rms_tracking": 0.5,   # Tracking (灰度) 摄像头内参 RMS 合格上限 (px)
    "intrinsic_rms_rgb": 1.3,         # RGB 摄像头内参 RMS 合格上限 (px)
    "full_extrinsics_intrinsics_rms_max": 0.5,  # Full-Extrinsics+Intrinsics-Extrinsics 阶段 RMS 合格上限 (严格小于)
    "joint_rms": {  # 联合标定 RMS (px)
        "excellent": 0.50,
        "good": 0.80,
        "acceptable": 1.50,
    },
    "detection_rate": {  # 标定板检测率 (%)
        "excellent": 60,
        "good": 45,
        "acceptable": 10,
    },
    # depth(TOF) 相机检测率合格线 (%)——TOF 检测率天然偏低，
    # 用全局线（默认 20）会把正常 TOF 误杀，故单独一档
    "detection_rate_depth": 10.0,
    "focal_length_diff_pct": 2.0,  # 同组焦距差异阈值 (%)
    "principal_point_shift_pct": 3.0,  # 同组主点偏移阈值 (% of image size)
    "outlier_pct": 0.1,  # 离群点比例阈值 (%)
    "accel_bias_max": 0.6,   # 加速度计 bias 分量绝对值上限
    "gyro_bias_max": 0.06,   # 陀螺仪 bias 分量绝对值上限
    # ── RGB 双目（rgb-left / rgb-right）判定阈值，可被命令行覆盖 ──
    "rgb_stereo_show": True,           # 展示开关；False 完全跳过（不计算/不展示/不判定）
    "rgb_stereo_judge": True,          # 判定开关；False 仅展示数值，不标 PASS/FAIL、不影响总评
    "rgb_baseline_nominal_mm": 65.0,       # 基线距离标称值 (mm)
    "rgb_baseline_tolerance_mm": 2.0,      # 基线距离公差 ±(mm)
    "rgb_check_components": True,          # 是否判定基线分量
    "rgb_nominal_bx_mm": -65.0,            # b_x 标称值 (mm)
    "rgb_nominal_by_mm": 0.0,              # b_y 标称值 (mm)
    "rgb_nominal_bz_mm": 0.0,              # b_z 标称值 (mm)
    "rgb_tolerance_bx_mm": 2.0,            # b_x 公差 ±(mm)
    "rgb_tolerance_by_mm": 2.5,            # b_y 公差 ±(mm)
    "rgb_tolerance_bz_mm": 1.0,            # b_z 公差 ±(mm)
    "rgb_check_angles": True,              # 是否判定双目角度
    "rgb_principal_axis_max_deg": 1.0,     # 双目主轴(光轴)夹角上限 (°)
    "rgb_relative_rotation_max_deg": 1.8,  # 两相机相对旋转角上限 (°)
    "rgb_center_ray_max_deg": 2.5,         # 中心射线夹角上限 (°)
}

# 单目纯视觉模式（--mono）：腕部单目 rig 以 useImu="false" 求解，
# device_calibration.xml 无 IMU 节点属正常——跳过 IMUNoise / IMU bias 判定。
MONO_MODE = False


# 退出码定义
EXIT_OK = 0  # 正常：报告生成成功，且总评 PASS
EXIT_FAIL = 2  # 不正常：存在多项业务失败（组合失败）
EXIT_FAIL_INTRINSIC_RMS = 20  # 不正常：至少一个相机内参 RMS 超阈值
EXIT_FAIL_FULL_EXT_RMS = 21  # 不正常：Full-Extrinsics+Intrinsics-Extrinsics RMS 超阈值
EXIT_FAIL_JOINT_RMS = 22  # 不正常：联合标定 RMS 超阈值
EXIT_FAIL_ACCEL_BIAS = 23  # 不正常：加速度计 bias 超阈值
EXIT_FAIL_GYRO_BIAS = 24  # 不正常：陀螺仪 bias 超阈值
EXIT_FAIL_IMUNOISE_NODE_MISSING = 25  # 不正常：XML 缺少 IMUNoise 节点
EXIT_FAIL_IMUNOISE_FIELD_MISSING = 26  # 不正常：IMUNoise 缺少必填字段
EXIT_FAIL_DETECTION_RATE = 27  # 不正常：至少一个相机检测率低于合格阈值
EXIT_FAIL_RGB_BASELINE = 28  # 不正常：RGB 双目基线距离超阈值
EXIT_FAIL_RGB_COMPONENT = 29  # 不正常：RGB 双目基线分量超阈值
EXIT_FAIL_RGB_ANGLE = 30  # 不正常：RGB 双目角度超阈值
EXIT_FAIL_JOINT_RMS_PRIOR = 31  # 不正常：联合标定第一阶段（RSPrior）RMS 超阈值
EXIT_FAIL_CONSISTENCY = 32  # 不正常：同组相机焦距一致性超阈值（评级 POOR）
EXIT_DIR_NOT_FOUND = 10  # 执行错误：输入目录不存在
EXIT_XML_MISSING = 11  # 执行错误：缺少 device_calibration.xml
EXIT_LOG_MISSING = 12  # 执行错误：缺少 Calib.log
EXIT_XML_PARSE_ERROR = 13  # 执行错误：XML 解析失败
EXIT_LOG_PARSE_ERROR = 14  # 执行错误：Log 解析失败
EXIT_REPORT_WRITE_ERROR = 15  # 执行错误：报告写入失败
EXIT_UNKNOWN_ERROR = 19  # 执行错误：其他未分类异常


def intrinsic_rms_limit(cam_name: str) -> float:
    """返回该相机内参 RMS 合格上限（px）：rgb-* 相机用宽松阈值，tracking 相机用严格阈值。"""
    if "rgb" in cam_name.lower():
        return THRESHOLDS["intrinsic_rms_rgb"]
    return THRESHOLDS["intrinsic_rms_tracking"]


def rating(value, thresholds, lower_is_better=True):
    """根据阈值给出评级: excellent / good / acceptable / poor"""
    if lower_is_better:
        if value <= thresholds["excellent"]:
            return "EXCELLENT"
        elif value <= thresholds["good"]:
            return "GOOD"
        elif value <= thresholds["acceptable"]:
            return "ACCEPTABLE"
        else:
            return "POOR"
    else:
        if value >= thresholds["excellent"]:
            return "EXCELLENT"
        elif value >= thresholds["good"]:
            return "GOOD"
        elif value >= thresholds["acceptable"]:
            return "ACCEPTABLE"
        else:
            return "POOR"


def rating_icon(level):
    icons = {"EXCELLENT": "[**]", "GOOD": "[OK]", "ACCEPTABLE": "[--]", "POOR": "[!!]"}
    return icons.get(level, "[??]")


# ─────────────────────────── XML 解析 ────────────────────────────────
def parse_xml(xml_path):
    """解析 device_calibration.xml"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    device_uid = root.attrib.get("deviceUID", "unknown")

    cameras = {}
    for cam_elem in root.findall("Camera"):
        name = cam_elem.attrib.get("cam_name") or cam_elem.attrib.get("name")
        cam_id = int(cam_elem.attrib.get("id", -1))

        calib = cam_elem.find("Calibration")
        size = list(map(float, calib.attrib["size"].split()))
        pp = list(map(float, calib.attrib["principal_point"].split()))
        fl = list(map(float, calib.attrib["focal_length"].split()))
        model = calib.attrib.get("model", "")
        rd = list(map(float, calib.attrib["radial_distortion"].split()))
        dist_limit = float(calib.attrib.get("distortion_limit", "0"))
        undist_limit = float(calib.attrib.get("undistortion_limit", "0"))

        rig = cam_elem.find("Rig")
        translation = list(map(float, rig.attrib["translation"].split()))
        rotation = list(map(float, rig.attrib["rowMajorRotationMat"].split()))

        rs_elem = cam_elem.find("RollingShutter")
        is_rolling = rs_elem is not None and rs_elem.attrib.get("isRollingShutter") == "true"
        linetime = float(rs_elem.attrib["linetime"]) if rs_elem is not None else None

        ta_elem = cam_elem.find("TimeAlignment")
        time_delta = float(ta_elem.attrib["delta"]) if ta_elem is not None else None

        cd = cam_elem.find("CaptureDetails")
        capture = {k: int(cd.attrib[k]) for k in cd.attrib} if cd is not None else {}

        vig = cam_elem.find("VignettingCorrection")
        vignette = None
        if vig is not None:
            vignette = {
                "center": list(map(float, vig.attrib["center"].split())),
                "coeffs": list(map(float, vig.attrib["coeffs"].split())),
            }

        cameras[name] = {
            "id": cam_id,
            "size": size,
            "principal_point": pp,
            "focal_length": fl,
            "model": model,
            "radial_distortion": rd,
            "distortion_limit": dist_limit,
            "undistortion_limit": undist_limit,
            "translation": translation,
            "rotation": rotation,
            "is_rolling_shutter": is_rolling,
            "linetime": linetime,
            "time_alignment": time_delta,
            "capture_details": capture,
            "vignetting": vignette,
        }

    # IMU / SFConfig
    sf = root.find("SFConfig")
    imu = {}
    xml_missing_checks = []
    if sf is not None:
        si = sf.find("Stateinit")
        if si is not None:
            imu["ombc"] = list(map(float, si.attrib["ombc"].split()))
            imu["tbc"] = list(map(float, si.attrib["tbc"].split()))
            imu["aBias"] = list(map(float, si.attrib["aBias"].split()))
            imu["wBias"] = list(map(float, si.attrib["wBias"].split()))
            imu["delta"] = float(si.attrib.get("delta", 0))
        noise = sf.find("IMUNoise")
        if noise is not None:
            # 必检项(默认): 只要求移动状态噪声字段。
            # stationaryAccelNoise / stationaryGyroNoise 改为可选，不再作为默认失败项。
            required_noise_fields = {
                "movingAccelNoise": "movingAccelNoise",
                "movingGyroNoise": "movingGyroNoise",
            }
            for attr_name, display_name in required_noise_fields.items():
                if attr_name not in noise.attrib:
                    xml_missing_checks.append(
                        f"device_calibration.xml 缺少 IMUNoise 字段: {display_name}"
                    )

            if "movingAccelNoise" in noise.attrib:
                imu["moving_accel_noise"] = float(noise.attrib["movingAccelNoise"])
            if "movingGyroNoise" in noise.attrib:
                imu["moving_gyro_noise"] = float(noise.attrib["movingGyroNoise"])
            if "stationaryAccelNoise" in noise.attrib:
                imu["stationary_accel_noise"] = float(noise.attrib["stationaryAccelNoise"])
            if "stationaryGyroNoise" in noise.attrib:
                imu["stationary_gyro_noise"] = float(noise.attrib["stationaryGyroNoise"])
        else:
            xml_missing_checks.append("device_calibration.xml 缺少 IMUNoise 节点")

    # 从 XML 尾部注释中提取检测率等统计
    detection_from_xml = {}
    calib_time_info = {}
    target_ar_error = {}
    try:
        with open(xml_path, "r") as f:
            content = f.read()
        comment_match = re.search(r"<!--Device ID.*?-->", content, re.DOTALL)
        if comment_match:
            comment_text = comment_match.group()
            # 解析检测率
            for m in re.finditer(
                r"Target (XRCalib-\w+) detected in camera ([\w-]+) (\d+)/(\d+) times",
                comment_text,
            ):
                target, cam, detected, total = m.groups()
                if cam not in detection_from_xml:
                    detection_from_xml[cam] = {}
                detection_from_xml[cam][target] = (int(detected), int(total))
            # 解析标定时间
            m = re.search(
                r"Calibration time (.+?)(?:\n|$)",
                comment_text,
            )
            if m:
                calib_time_line = m.group(1).strip()
            m = re.search(
                r"Pattern detection time ([0-9.]+)s, calibration time ([0-9.]+)s, total ([0-9.]+)s",
                comment_text,
            )
            if m:
                calib_time_info = {
                    "detection_s": float(m.group(1)),
                    "calibration_s": float(m.group(2)),
                    "total_s": float(m.group(3)),
                }
            # 解析 AR error
            for m in re.finditer(r"(XRCalib-\w+):([0-9.]+)", comment_text):
                target_ar_error[m.group(1)] = float(m.group(2))
    except Exception:
        pass

    return (
        device_uid,
        cameras,
        imu,
        detection_from_xml,
        calib_time_info,
        target_ar_error,
        xml_missing_checks,
    )


# ─────────────────────────── Log 解析 ────────────────────────────────
def parse_log(log_path):
    """解析 Calib.log 中的关键指标"""
    results = {
        "detection": {},
        "selection": {},
        "intrinsic": {},
        "extrinsic": {},
        "warnings": [],
        "special_checks": [],
        "calibration_time": {},
        "target_ar_error": {},
    }

    with open(log_path, "r", errors="replace") as f:
        content = f.read()

    # Pattern detection
    det_pattern = re.compile(
        r"Target (XRCalib-\w+) detected in camera ([\w-]+) (\d+)/(\d+) times"
    )
    for m in det_pattern.finditer(content):
        target, cam, detected, total = m.groups()
        if cam not in results["detection"]:
            results["detection"][cam] = {}
        results["detection"][cam][target] = (int(detected), int(total))

    # Pattern selection
    sel_pattern = re.compile(
        r"([\w-]+)[\s-]Remove redundant detections: Selected (\d+)/(\d+) timestamps"
    )
    for m in sel_pattern.finditer(content):
        cam, selected, total = m.groups()
        results["selection"][cam] = (int(selected), int(total))

    # Intrinsic calibration
    # 先找离群点信息
    outlier_blocks = re.findall(
        r"(\d+)/(\d+) target prior estimations failed; (\d+)/(\d+) outlier dot detections removed \(([0-9.]+)%\)",
        content,
    )

    intrin_pattern = re.compile(
        r"Full-([\w-]+) (\d+) constraints, (\d+) vbles, (\d+) free vbles, ([0-9.]+) pixels RMS residual"
    )
    intrin_matches = list(intrin_pattern.finditer(content))
    for i, m in enumerate(intrin_matches):
        cam = m.group(1)
        constraints = int(m.group(2))
        rms = float(m.group(5))
        outlier_info = outlier_blocks[i * 2] if i * 2 < len(outlier_blocks) else None
        outlier_pct = float(outlier_info[4]) if outlier_info else 0
        results["intrinsic"][cam] = {
            "constraints": constraints,
            "rms": rms,
            "outlier_pct": outlier_pct,
        }

    # Extrinsic / IMU calibration
    # Note: stage name may contain '+' (e.g. Full-Extrinsics+Intrinsics-Extrinsics),
    # so [\w+\-] is used. When a stage appears multiple times the last match wins
    # (dict key overwrite), which gives the final-pass RMS as required.
    ext_pattern = re.compile(
        r"(CalibrateIMU[\w-]+|Full-Extrinsics[\w+\-]+) (\d+) constraints, (\d+) vbles, (\d+) free vbles, ([0-9.]+) pixels RMS residual"
    )
    for m in ext_pattern.finditer(content):
        stage = m.group(1)
        rms = float(m.group(5))
        results["extrinsic"][stage] = {
            "constraints": int(m.group(2)),
            "rms": rms,
        }

    # Baseline info
    baseline_pattern = re.compile(
        r"([\w-]+) after extrinsic optimization: Baseline.*?([0-9.]+)m;.*?([0-9.]+) degrees.*?([0-9.]+) pixels/degree"
    )
    for m in baseline_pattern.finditer(content):
        cam = m.group(1)
        if "baselines" not in results["extrinsic"]:
            results["extrinsic"]["baselines"] = {}
        results["extrinsic"]["baselines"][cam] = {
            "baseline_m": float(m.group(2)),
            "angle_deg": float(m.group(3)),
            "pixels_per_deg": float(m.group(4)),
        }

    # Warnings
    warn_pattern = re.compile(r"AR WARNING: (.+)")
    for m in warn_pattern.finditer(content):
        results["warnings"].append(m.group(1))

    # XRCalib 特定检查项
    # 示例: Minimum angular acceleration is 14.967816 rad/s²; recommended minimum is 15
    min_ang_accel_pattern = re.compile(
        r"Minimum angular acceleration is\s+[0-9.]+\s+rad/s(?:²|\^2);\s+recommended minimum is\s+[0-9.]+"
    )
    for m in min_ang_accel_pattern.finditer(content):
        results["special_checks"].append(m.group(0))

    # # 示例: Too few measurements to calculate IMU0 Accel noise when stationary
    # imu_noise_pattern = re.compile(
    #     r"Too few measurements to calculate IMU\d+\s+Accel noise when stationary"
    # )
    # for m in imu_noise_pattern.finditer(content):
    #     results["special_checks"].append(m.group(0))

    # Calibration time
    time_pattern = re.compile(
        r"Pattern detection time ([0-9.]+)s, calibration time ([0-9.]+)s, total ([0-9.]+)s"
    )
    m = time_pattern.search(content)
    if m:
        results["calibration_time"] = {
            "detection_s": float(m.group(1)),
            "calibration_s": float(m.group(2)),
            "total_s": float(m.group(3)),
        }

    # Target AR error
    ar_pattern = re.compile(r"(XRCalib-\w+):([0-9.]+)")
    for m in ar_pattern.finditer(content):
        results["target_ar_error"][m.group(1)] = float(m.group(2))

    return results


def parse_calib_check_log(work_dir):
    """解析 GT_Calib_Checker_Api 生成的 CalibCheck.log（RGB 光轴夹角检测记录）。

    仅做记录展示，不参与 PASS/FAIL 判定。
    返回 dict:
      - found: 是否找到日志文件
      - verdict: 日志原文结论 ("geo check pass" / "we detected badGeo" / None)
      - theta: 光轴夹角（度），解析失败为 None
      - euler: 相对欧拉角 [yaw, pitch, roll]，解析失败为 None
    """
    result = {"found": False, "verdict": None, "theta": None, "euler": None}
    # work_dir 可能是标定结果根目录（.../{serial}）或 qvrdataset 目录本身，两种形态都兼容
    candidates = [
        os.path.join(work_dir, "qvrdataset", "CalibCheck.log"),
        os.path.join(work_dir, "CalibCheck.log"),
    ]
    log_path = next((p for p in candidates if os.path.exists(p)), None)
    if log_path is None:
        return result

    result["found"] = True
    try:
        with open(log_path, "r", errors="replace") as f:
            content = f.read()
    except OSError:
        return result

    m = re.search(r"(we detected badGeo|geo check pass):theta=([0-9.eE+-]+)", content)
    if m:
        result["verdict"] = m.group(1)
        result["theta"] = float(m.group(2))

    m = re.search(r"euler=\[([^\]]+)\]", content)
    if m:
        try:
            result["euler"] = [float(x) for x in m.group(1).split()]
        except ValueError:
            pass
    return result


# ─────────────────────────── 报告生成 ────────────────────────────────
def rotation_matrix_to_angles(R_flat):
    """3x3 行主序旋转矩阵 → 欧拉角 (度)"""
    R = [R_flat[i * 3 : (i + 1) * 3] for i in range(3)]
    ry = math.degrees(math.asin(max(-1, min(1, R[0][2]))))
    rz = math.degrees(math.atan2(-R[0][1], R[0][0]))
    rx = math.degrees(math.atan2(-R[1][2], R[2][2]))
    return rx, ry, rz


def vec_norm(v):
    return math.sqrt(sum(x * x for x in v))


def angle_between_axes(R1_flat, R2_flat):
    """计算两个相机主轴之间的夹角 (度)"""
    # 主轴 = Z 轴 = 旋转矩阵第三列
    z1 = [R1_flat[2], R1_flat[5], R1_flat[8]]
    z2 = [R2_flat[2], R2_flat[5], R2_flat[8]]
    dot = sum(a * b for a, b in zip(z1, z2))
    cos_a = max(-1, min(1, abs(dot)))
    return math.degrees(math.acos(cos_a))


# ───────────────────── RGB 双目几何计算 ──────────────────────────────
def _mat_transpose(R_flat):
    """3x3 行主序矩阵转置。"""
    return [R_flat[c * 3 + r] for r in range(3) for c in range(3)]


def _mat_vec_mul(R_flat, v):
    """3x3 行主序矩阵 × 3 向量。"""
    return [
        R_flat[0] * v[0] + R_flat[1] * v[1] + R_flat[2] * v[2],
        R_flat[3] * v[0] + R_flat[4] * v[1] + R_flat[5] * v[2],
        R_flat[6] * v[0] + R_flat[7] * v[1] + R_flat[8] * v[2],
    ]


def _mat_mul(A, B):
    """3x3 行主序矩阵相乘 A·B。"""
    out = [0.0] * 9
    for r in range(3):
        for c in range(3):
            out[r * 3 + c] = sum(A[r * 3 + k] * B[k * 3 + c] for k in range(3))
    return out


def compute_rgb_stereo(cameras):
    """计算 rgb-left / rgb-right 双目几何：基线距离、分量、角度。

    【同步提醒】本计算逻辑与独立测试脚本 rgb_stereo_check.py 中的同名函数重复。
      正式流程（本文件）: resources/CheckResult/parse_calib.py
      测试脚本          : resources/RgbStereoCheck/rgb_stereo_check.py
      修改算法/阈值时，请同步修改两处，避免结果不一致。

    返回 dict；任一相机缺失时返回 None。
      - baseline_mm: 基线距离 (mm)
      - delta_l_mm: 基线距离偏差 (mm) = 实测 - 标称
      - components_mm: [bx, by, bz] 以 Rig（参考）坐标系表示 (mm)
      - principal_axis_deg: 双目主轴(光轴)夹角 (°)
      - relative_rotation_deg: 相对旋转角 (°)
      - center_ray_deg: 中心射线夹角 (°)
    """
    if "rgb-left" not in cameras or "rgb-right" not in cameras:
        return None
    left = cameras["rgb-left"]
    right = cameras["rgb-right"]
    t_l, R_l = left["translation"], left["rotation"]
    t_r, R_r = right["translation"], right["rotation"]

    # Rig 坐标系下的光心差
    dt = [t_r[i] - t_l[i] for i in range(3)]
    baseline_m = vec_norm(dt)

    # 基线分量：直接使用 Rig（参考）坐标系下的光心差，不做坐标系旋转。
    # 原因：rgb-left 相机相对 Rig 转了近 90°，若旋到相机系会把主基线换到错误轴上，
    # 导致 b_y/b_z 出现虚假的超大值。Rig 系分量才是结构上的真实相对位置。
    comp = dt

    # 主轴(光轴 Z)夹角
    principal_axis_deg = angle_between_axes(R_l, R_r)

    # 相对旋转角: R_rel = R_left^T · R_right 的转轴角
    R_l_T = _mat_transpose(R_l)
    R_rel = _mat_mul(R_l_T, R_r)
    trace = R_rel[0] + R_rel[4] + R_rel[8]
    cos_rel = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    relative_rotation_deg = math.degrees(math.acos(cos_rel))

    # 中心射线夹角: 过主点的实际射线方向（在各自相机坐标系下）
    # 射线方向 = [(ppx-cx)/fx, (ppy-cy)/fy, 1]，此处主点即 cx,cy 本身，故取过主点的
    # 中心视线方向约等于相机 Z 轴；结合主点偏移对视线方向做修正。
    def _center_ray(cam):
        pp = cam["principal_point"]
        fl = cam["focal_length"]
        size = cam["size"]
        # 图像中心相对主点的偏移，换算成视线方向（相机坐标系）
        dx = (size[0] / 2.0 - pp[0]) / fl[0]
        dy = (size[1] / 2.0 - pp[1]) / fl[1]
        v = [dx, dy, 1.0]
        n = vec_norm(v)
        return [x / n for x in v]

    ray_l_cam = _center_ray(left)
    ray_r_cam = _center_ray(right)
    # 转到 Rig 坐标系比较：R · ray
    ray_l = _mat_vec_mul(R_l, ray_l_cam)
    ray_r = _mat_vec_mul(R_r, ray_r_cam)
    dot = sum(a * b for a, b in zip(ray_l, ray_r))
    cos_ray = max(-1.0, min(1.0, dot))
    center_ray_deg = math.degrees(math.acos(cos_ray))

    nominal = THRESHOLDS["rgb_baseline_nominal_mm"]
    baseline_mm = baseline_m * 1000.0
    return {
        "baseline_mm": baseline_mm,
        "delta_l_mm": baseline_mm - nominal,
        "components_mm": [c * 1000.0 for c in comp],
        "principal_axis_deg": principal_axis_deg,
        "relative_rotation_deg": relative_rotation_deg,
        "center_ray_deg": center_ray_deg,
        "left_translation_m": t_l,
        "right_translation_m": t_r,
    }


def evaluate_rgb_stereo(stereo):
    """对 RGB 双目结果按阈值判定，返回 (fail_codes, violations)。

    violations 为白话反馈（含维修建议），面向产线操作员。
    """
    fail_codes = []
    violations = []
    # judge=False 时仅展示数值，不参与判定
    if stereo is None or not THRESHOLDS.get("rgb_stereo_judge", True):
        return fail_codes, violations

    # ── 基线距离 ──
    nominal = THRESHOLDS["rgb_baseline_nominal_mm"]
    tol = THRESHOLDS["rgb_baseline_tolerance_mm"]
    baseline_mm = stereo["baseline_mm"]
    lo, hi = nominal - tol, nominal + tol
    if not (lo <= baseline_mm <= hi):
        fail_codes.append(EXIT_FAIL_RGB_BASELINE)
        violations.append(
            f"两个RGB摄像头之间的距离不对，实测 {baseline_mm:.1f} mm，"
            f"正常应在 {lo:.1f}~{hi:.1f} mm 之间。"
            f"请检查两个摄像头是否装歪、支架是否松动或变形，重新装配后再标定。"
        )

    # ── 基线分量 ──
    if THRESHOLDS.get("rgb_check_components", True):
        bx, by, bz = stereo["components_mm"]
        nbx, nby, nbz = (
            THRESHOLDS["rgb_nominal_bx_mm"],
            THRESHOLDS["rgb_nominal_by_mm"],
            THRESHOLDS["rgb_nominal_bz_mm"],
        )
        tbx, tby, tbz = (
            THRESHOLDS["rgb_tolerance_bx_mm"],
            THRESHOLDS["rgb_tolerance_by_mm"],
            THRESHOLDS["rgb_tolerance_bz_mm"],
        )
        if abs(bx - nbx) > tbx:
            fail_codes.append(EXIT_FAIL_RGB_COMPONENT)
            violations.append(
                f"两个RGB摄像头左右间距不对，差了 {abs(bx - nbx):.1f} mm（正常不超过 {tbx:.1f} mm）。"
                f"请检查摄像头安装孔位是否对准、支架有无变形。"
            )
        if abs(by - nby) > tby:
            fail_codes.append(EXIT_FAIL_RGB_COMPONENT)
            violations.append(
                f"两个RGB摄像头一高一低，上下错开了 {abs(by - nby):.1f} mm（正常不超过 {tby:.1f} mm）。"
                f"请检查摄像头有没有装斜、固定螺丝是否锁紧，把两个摄像头调到同一水平线上再标定。"
            )
        if abs(bz - nbz) > tbz:
            fail_codes.append(EXIT_FAIL_RGB_COMPONENT)
            violations.append(
                f"两个RGB摄像头一前一后，错开了 {abs(bz - nbz):.1f} mm（正常不超过 {tbz:.1f} mm）。"
                f"请检查摄像头安装位置是否到位、有没有没推到底，装平后再标定。"
            )

    # ── 双目角度 ──
    if THRESHOLDS.get("rgb_check_angles", True):
        pa = stereo["principal_axis_deg"]
        rr = stereo["relative_rotation_deg"]
        cr = stereo["center_ray_deg"]
        pa_max = THRESHOLDS["rgb_principal_axis_max_deg"]
        rr_max = THRESHOLDS["rgb_relative_rotation_max_deg"]
        cr_max = THRESHOLDS["rgb_center_ray_max_deg"]
        if pa > pa_max:
            fail_codes.append(EXIT_FAIL_RGB_ANGLE)
            violations.append(
                f"两个RGB摄像头朝向不一致，偏了 {pa:.2f} 度（正常不超过 {pa_max:.1f} 度）。"
                f"请检查摄像头有没有被碰歪，镜头朝向调正后再标定。"
            )
        if rr > rr_max:
            fail_codes.append(EXIT_FAIL_RGB_ANGLE)
            violations.append(
                f"两个RGB摄像头整体拧了一个角度，偏了 {rr:.2f} 度（正常不超过 {rr_max:.1f} 度）。"
                f"请检查摄像头是否装正、有无旋转松动。"
            )
        if cr > cr_max:
            fail_codes.append(EXIT_FAIL_RGB_ANGLE)
            violations.append(
                f"两个RGB摄像头看同一个点的方向对不上，偏了 {cr:.2f} 度（正常不超过 {cr_max:.1f} 度）。"
                f"请检查镜头朝向和安装是否到位。"
            )

    # 去重保持顺序
    dedup = []
    for c in fail_codes:
        if c not in dedup:
            dedup.append(c)
    return dedup, violations


def collect_bias_violations(imu):
    """收集 IMU bias 超阈值项。"""
    bias_violations = []
    ab_max = THRESHOLDS["accel_bias_max"]
    wb_max = THRESHOLDS["gyro_bias_max"]

    if "aBias" in imu:
        for i, v in enumerate(imu["aBias"]):
            if abs(v) > ab_max:
                bias_violations.append(
                    f"Accel bias[{i}] = {v:.4f} 超阈值 ±{ab_max}"
                )

    if "wBias" in imu:
        for i, v in enumerate(imu["wBias"]):
            if abs(v) > wb_max:
                bias_violations.append(
                    f"Gyro bias[{i}] = {v:.6f} 超阈值 ±{wb_max}"
                )

    return bias_violations


# 同组一致性对比对（label 用于报告展示）
CONSISTENCY_PAIRS = [
    ("trackingA", "trackingB", "Tracking 组"),
    ("ctrl-trackingA", "ctrl-trackingB", "Ctrl-Tracking 组"),
    ("rgb-left", "rgb-right", "RGB 组"),
]


def compute_consistency(cameras):
    """计算同组相机一致性评级（GOOD / ACCEPTABLE / POOR）。

    POOR = 同组焦距差异 > focal_length_diff_pct（管控项 → 整机 FAIL，退出码 32）
    ACCEPTABLE = 主点偏移 > principal_point_shift_pct（仅提示，不判定）
    单相机 rig（如腕部单目）返回空表，不参与判定。

    返回 (results, issues)：
      results: 每组 {label, n1, n2, fl_diff_pct, pp_shift_pct, pp_shift_str,
                     consistency, fl_threshold_pct, pp_threshold_pct, issues}
      issues:  全部超差提示文案（报告"关注事项"展示）
    """
    results = []
    issues = []
    if len(cameras) <= 1:
        return results, issues

    for n1, n2, label in CONSISTENCY_PAIRS:
        if n1 not in cameras or n2 not in cameras:
            continue
        c1, c2 = cameras[n1], cameras[n2]
        fl1, fl2 = c1["focal_length"][0], c2["focal_length"][0]
        fl_diff_pct = abs(fl1 - fl2) / ((fl1 + fl2) / 2) * 100

        pp1, pp2 = c1["principal_point"], c2["principal_point"]
        pp_shift = (abs(pp1[0] - pp2[0]), abs(pp1[1] - pp2[1]))

        # 主点偏移占图像尺寸比例
        img_size = max(c1["size"])
        pp_shift_pct = math.sqrt(pp_shift[0] ** 2 + pp_shift[1] ** 2) / img_size * 100

        consistency = "GOOD"
        pair_issues = []
        if fl_diff_pct > THRESHOLDS["focal_length_diff_pct"]:
            consistency = "POOR"
            pair_issues.append(
                f"{n1} vs {n2}: 焦距差异 {fl_diff_pct:.2f}% 超过阈值 "
                f"{THRESHOLDS['focal_length_diff_pct']}%"
            )
        if pp_shift_pct > THRESHOLDS["principal_point_shift_pct"]:
            consistency = "ACCEPTABLE" if consistency == "GOOD" else consistency
            pair_issues.append(
                f"{n1} vs {n2}: 主点偏移 {pp_shift_pct:.2f}% 超过阈值 "
                f"{THRESHOLDS['principal_point_shift_pct']}%"
            )

        issues.extend(pair_issues)
        results.append({
            "label": label,
            "n1": n1,
            "n2": n2,
            "fl_diff_pct": fl_diff_pct,
            "pp_shift_pct": pp_shift_pct,
            "pp_shift_str": f"({pp_shift[0]:.1f}, {pp_shift[1]:.1f})",
            "consistency": consistency,
            "fl_threshold_pct": THRESHOLDS["focal_length_diff_pct"],
            "pp_threshold_pct": THRESHOLDS["principal_point_shift_pct"],
            "issues": pair_issues,
        })

    return results, issues


def collect_failure_codes(log_data, imu, xml_missing_checks=None):
    """收集失败原因对应的退出码。"""
    fail_codes = []
    intrin = log_data.get("intrinsic", {})
    ext = log_data.get("extrinsic", {})
    det = log_data.get("detection", {})
    xml_missing_checks = xml_missing_checks or []

    # 1) 内参 RMS 超阈值
    if any(intrin[cam]["rms"] > intrinsic_rms_limit(cam) for cam in intrin):
        fail_codes.append(EXIT_FAIL_INTRINSIC_RMS)

    # 2) Full-Extrinsics+Intrinsics-Extrinsics 阶段 RMS 超阈值
    full_ext_rms = ext.get("Full-Extrinsics+Intrinsics-Extrinsics", {}).get("rms", "N/A")
    if isinstance(full_ext_rms, float) and full_ext_rms >= THRESHOLDS["full_extrinsics_intrinsics_rms_max"]:
        fail_codes.append(EXIT_FAIL_FULL_EXT_RMS)

    # 3) 联合标定 RMS 超阈值
    joint_rms = ext.get("CalibrateIMU-robust-Trajectory-Extrinsics-Intrinsics-Full", {}).get("rms", "N/A")
    if isinstance(joint_rms, float) and joint_rms > THRESHOLDS["joint_rms"]["acceptable"]:
        fail_codes.append(EXIT_FAIL_JOINT_RMS)

    # 3.1) 联合标定第一阶段（RSPrior）RMS 超阈值（评级 POOR 同样管控）
    prior_rms = ext.get(
        "CalibrateIMU-robust-biasConstraint-Trajectory-Extrinsics-RSPrior", {}
    ).get("rms", "N/A")
    if isinstance(prior_rms, float) and prior_rms > THRESHOLDS["joint_rms"]["acceptable"]:
        fail_codes.append(EXIT_FAIL_JOINT_RMS_PRIOR)

    # 4) IMU bias 超阈值（区分 accel / gyro；单目纯视觉模式无 IMU，跳过）
    if not MONO_MODE:
        accel_bias_fail = any(abs(v) > THRESHOLDS["accel_bias_max"] for v in imu.get("aBias", []))
        gyro_bias_fail = any(abs(v) > THRESHOLDS["gyro_bias_max"] for v in imu.get("wBias", []))
        if accel_bias_fail:
            fail_codes.append(EXIT_FAIL_ACCEL_BIAS)
        if gyro_bias_fail:
            fail_codes.append(EXIT_FAIL_GYRO_BIAS)

    # 5) IMUNoise 缺失（节点 / 字段；单目纯视觉模式 useImu=false 求解，
    #    输出无 IMU 节点属正常，跳过该判定）
    if not MONO_MODE:
        if any("缺少 IMUNoise 节点" in item for item in xml_missing_checks):
            fail_codes.append(EXIT_FAIL_IMUNOISE_NODE_MISSING)
        if any("缺少 IMUNoise 字段" in item for item in xml_missing_checks):
            fail_codes.append(EXIT_FAIL_IMUNOISE_FIELD_MISSING)

    # 6) 检测率低于合格阈值（depth(TOF) 相机用独立合格线，其余相机用全局线）
    detection_rate_acceptable = THRESHOLDS["detection_rate"]["acceptable"]
    detection_rate_depth = THRESHOLDS["detection_rate_depth"]
    for cam_name in det:
        d = det[cam_name]
        total_det = sum(v[0] for v in d.values())
        total_all = sum(v[1] for v in d.values())
        rate = (total_det / total_all * 100) if total_all > 0 else 0
        limit = detection_rate_depth if "depth" in cam_name.lower() else detection_rate_acceptable
        if rate < limit:
            fail_codes.append(EXIT_FAIL_DETECTION_RATE)
            break  # 只要至少一个摄像头检测率不达标，就记录失败

    # 7) RGB 双目（基线 / 分量 / 角度）
    rgb_stereo = log_data.get("rgb_stereo")
    if rgb_stereo is not None:
        stereo_codes, _ = evaluate_rgb_stereo(rgb_stereo)
        fail_codes.extend(stereo_codes)

    # 8) 同组一致性 POOR（焦距差异超阈值；主点偏移仅提示不判定）
    for item in log_data.get("consistency", []):
        if item.get("consistency") == "POOR":
            fail_codes.append(EXIT_FAIL_CONSISTENCY)
            break  # 任一组 POOR 即记录一次失败，具体组别由 JSON 报告展示

    # 去重并保持顺序
    dedup = []
    for code in fail_codes:
        if code not in dedup:
            dedup.append(code)
    return dedup


def evaluate_overall_status(log_data, imu, xml_missing_checks=None):
    """返回总体状态字符串: PASS / FAIL。"""
    return "PASS" if not collect_failure_codes(log_data, imu, xml_missing_checks) else "FAIL"


def resolve_status_and_exit_code(log_data, imu, xml_missing_checks=None):
    """统一计算总评与退出码，确保 PASS 仅在 EXIT_OK 时成立。"""
    fail_codes = collect_failure_codes(log_data, imu, xml_missing_checks)
    if not fail_codes:
        exit_code = EXIT_OK
    elif len(fail_codes) == 1:
        exit_code = fail_codes[0]
    else:
        exit_code = EXIT_FAIL

    overall = "PASS" if exit_code == EXIT_OK else "FAIL"
    return overall, fail_codes, exit_code


def generate_report(device_uid, cameras, imu, log_data, xml_missing_checks=None):
    """生成结构化标定报告"""
    lines = []
    sep = "=" * 72

    def w(text=""):
        lines.append(text)

    def section(title):
        w()
        w(sep)
        w(f"  {title}")
        w(sep)

    def subsection(title):
        w()
        w(f"--- {title} ---")

    # ── 基本信息 ──
    section("设备基本信息")
    w(f"  设备 UID  : {device_uid}")
    ct = log_data["calibration_time"]
    if ct:
        w(f"  标定耗时  : 检测 {ct['detection_s']:.1f}s + 优化 {ct['calibration_s']:.1f}s = {ct['total_s']:.1f}s")
    ar = log_data["target_ar_error"]
    if ar:
        w(f"  标定板 AR 误差上限 : {', '.join(f'{k}: {v:.5f}' for k, v in ar.items())}")
    w(f"  摄像头数量 : {len(cameras)}")

    # ── 摄像头内参 ──
    section("摄像头内参")
    w(f"  {'摄像头':<18} {'分辨率':>10} {'焦距(px)':>12} {'主点(px)':>22} {'模型':>22} {'快门':>6}")
    w("  " + "-" * 96)
    for name in sorted(cameras, key=lambda n: cameras[n]["id"]):
        c = cameras[name]
        w_val, h_val = c["size"]
        fl = c["focal_length"][0]
        pp = c["principal_point"]
        shutter = "Rolling" if c["is_rolling_shutter"] else "Global"
        w(f"  {name:<18} {int(w_val)}x{int(h_val):>4} {fl:>12.2f} ({pp[0]:.1f}, {pp[1]:.1f}){'':>8} {c['model']:>22} {shutter:>6}")

    # ── 标定板检测率 ──
    section("标定板检测率 & 清晰度评估")
    w(f"  {'摄像头':<18} {'A板':>12} {'B板':>12} {'综合检测率':>12} {'评级':>10}")
    w("  " + "-" * 70)
    det = log_data["detection"]
    for name in sorted(cameras, key=lambda n: cameras[n]["id"]):
        if name in det:
            d = det[name]
            targets = sorted(d.keys())
            det_a = d.get(targets[0], (0, 0)) if len(targets) > 0 else (0, 0)
            det_b = d.get(targets[1], (0, 0)) if len(targets) > 1 else (0, 0)
            total_det = det_a[0] + det_b[0]
            total_all = det_a[1] + det_b[1]
            rate = (total_det / total_all * 100) if total_all > 0 else 0
            r = rating(rate, THRESHOLDS["detection_rate"], lower_is_better=False)
            w(f"  {name:<18} {det_a[0]:>4}/{det_a[1]:<4} {det_b[0]:>4}/{det_b[1]:<4} {rate:>10.1f}%  {rating_icon(r)} {r}")

    # ── 内参精度 ──
    section("内参标定精度 (RMS 残差)")
    w(f"  {'摄像头':<18} {'残差(px)':>10} {'约束数':>10} {'离群点%':>10} {'合格阈值(px)':>14} {'结果':>8}")
    w("  " + "-" * 72)
    intrin = log_data["intrinsic"]
    for name in sorted(cameras, key=lambda n: cameras[n]["id"]):
        if name in intrin:
            d = intrin[name]
            lim = intrinsic_rms_limit(name)
            ok = d["rms"] <= lim
            icon = "[OK]" if ok else "[!!]"
            result = "PASS" if ok else "FAIL"
            w(f"  {name:<18} {d['rms']:>10.4f} {d['constraints']:>10} {d['outlier_pct']:>9.3f}%  {lim:>12.2f}  {icon} {result}")

    # ── 联合标定精度 ──
    section("联合标定精度 (外参 + IMU)")
    ext = log_data["extrinsic"]
    w(f"  {'阶段':<55} {'RMS(px)':>10} {'评级':>10}")
    w("  " + "-" * 80)
    for stage in [
        "CalibrateIMU-robust-biasConstraint-Trajectory-Extrinsics-RSPrior",
        "Full-Extrinsics+Intrinsics-Extrinsics",
        "CalibrateIMU-robust-Trajectory-Extrinsics-Intrinsics-Full",
    ]:
        if stage in ext:
            rms = ext[stage]["rms"]
            display = stage[:52] + "..." if len(stage) > 55 else stage
            if stage == "Full-Extrinsics+Intrinsics-Extrinsics":
                lim = THRESHOLDS["full_extrinsics_intrinsics_rms_max"]
                ok = rms < lim
                icon = "[OK]" if ok else "[!!]"
                result = "PASS" if ok else "FAIL"
                w(f"  {display:<55} {rms:>10.4f} {icon} {result} (阈值 < {lim})")
            else:
                r = rating(rms, THRESHOLDS["joint_rms"])
                w(f"  {display:<55} {rms:>10.4f} {rating_icon(r)} {r}")

    # ── 外参几何（单相机 rig 无相机间外参，跳过空表）──
    if len(cameras) > 1:
        subsection("外参几何关系 (相对 trackingA)")
        bl = ext.get("baselines", {})
        w(f"  {'摄像头':<18} {'基线(mm)':>10} {'主轴夹角':>10} {'角分辨率(px/°)':>16}")
        w("  " + "-" * 60)
        for name in ["trackingB", "ctrl-trackingA", "ctrl-trackingB", "rgb-left", "rgb-right"]:
            if name in bl:
                b = bl[name]
                w(f"  {name:<18} {b['baseline_m']*1000:>10.1f} {b['angle_deg']:>9.1f}° {b['pixels_per_deg']:>14.2f}")
    else:
        subsection("外参几何关系")
        w("  单相机标定：无相机间外参几何项（相机即 rig 原点）")

    # ── RGB 光轴夹角检测记录（GT Calib Check，仅记录不判定）──
    calib_check = log_data.get("calib_check")
    if calib_check and calib_check.get("found"):
        subsection("RGB 光轴夹角检测记录 (GT Calib Check)")
        if calib_check["theta"] is not None:
            w(f"  光轴夹角 theta : {calib_check['theta']:.4f}°")
        if calib_check.get("euler"):
            e = calib_check["euler"]
            w(f"  相对欧拉角     : yaw={e[0]:.4f}°, pitch={e[1]:.4f}°, roll={e[2]:.4f}°")
        if calib_check["theta"] is None and not calib_check.get("euler"):
            w("  日志中未找到夹角数据")

    # ── RGB 双目几何（基线 + 分量 + 角度）──
    stereo = log_data.get("rgb_stereo")
    if stereo:
        judge = THRESHOLDS.get("rgb_stereo_judge", True)
        subsection("RGB 双目几何 (rgb-left / rgb-right)" + ("" if judge else "  [仅展示不判定]"))
        nominal = THRESHOLDS["rgb_baseline_nominal_mm"]
        tol = THRESHOLDS["rgb_baseline_tolerance_mm"]
        lo, hi = nominal - tol, nominal + tol
        bl = stereo["baseline_mm"]
        bl_ok = lo <= bl <= hi
        bl_mark = f"  {'[OK]' if bl_ok else '[!!]'}" if judge else ""
        w(f"  基线距离       : {bl:.3f} mm  (偏差 {stereo['delta_l_mm']:+.3f} mm, 正常 {lo:.1f}~{hi:.1f}){bl_mark}")
        bx, by, bz = stereo["components_mm"]
        w(f"  基线分量 (b_x) : {bx:.3f} mm  (标称 {THRESHOLDS['rgb_nominal_bx_mm']:.1f} ±{THRESHOLDS['rgb_tolerance_bx_mm']:.1f})")
        w(f"  基线分量 (b_y) : {by:.3f} mm  (标称 {THRESHOLDS['rgb_nominal_by_mm']:.1f} ±{THRESHOLDS['rgb_tolerance_by_mm']:.1f})")
        w(f"  基线分量 (b_z) : {bz:.3f} mm  (标称 {THRESHOLDS['rgb_nominal_bz_mm']:.1f} ±{THRESHOLDS['rgb_tolerance_bz_mm']:.1f})")
        w(f"  双目主轴夹角   : {stereo['principal_axis_deg']:.3f}°  (上限 {THRESHOLDS['rgb_principal_axis_max_deg']:.1f}°)")
        w(f"  相对旋转角     : {stereo['relative_rotation_deg']:.3f}°  (上限 {THRESHOLDS['rgb_relative_rotation_max_deg']:.1f}°)")
        w(f"  中心射线夹角   : {stereo['center_ray_deg']:.3f}°  (上限 {THRESHOLDS['rgb_center_ray_max_deg']:.1f}°)")
        # 白话失败反馈（仅判定模式下）
        if judge:
            _, violations = evaluate_rgb_stereo(stereo)
            if violations:
                w()
                w("  双目检查结果:")
                for v in violations:
                    w(f"    [!!] {v}")

    # ── 一致性分析（单相机 rig 无组间对比，跳过空表）──
    # 评级与判定共用 compute_consistency 结果（main 中已写入 log_data["consistency"]）
    consistency_results = log_data.get("consistency", [])
    issues = []
    if len(cameras) > 1:
        section("摄像头一致性分析")

        w(f"  {'对比组':<24} {'焦距差%':>10} {'主点偏移(px)':>16} {'评级':>10}")
        w("  " + "-" * 66)

        for item in consistency_results:
            r = rating_icon(item["consistency"])
            w(f"  {item['label']:<24} {item['fl_diff_pct']:>9.3f}% {item['pp_shift_str']}{'':>4} {r} {item['consistency']}")
            issues.extend(item["issues"])

        # 同组内参残差对比
        subsection("同组残差一致性")
        for n1, n2, label in CONSISTENCY_PAIRS:
            if n1 in intrin and n2 in intrin:
                rms1, rms2 = intrin[n1]["rms"], intrin[n2]["rms"]
                diff = abs(rms1 - rms2)
                w(f"  {label}: {n1}={rms1:.4f}px, {n2}={rms2:.4f}px, 差值={diff:.4f}px")
    else:
        section("摄像头一致性分析")
        w("  单相机标定：无多相机一致性对比项")

    # ── IMU ──
    section("IMU 标定结果")
    if MONO_MODE:
        w("  单目纯视觉模式（useImu=false）：本模式不包含 IMU 标定项")
    elif imu:
        w(f"  加速度计噪声 : {imu.get('moving_accel_noise', 'N/A')}")
        w(f"  陀螺仪噪声   : {imu.get('moving_gyro_noise', 'N/A')}")
        w(f"  时间对齐     : {imu.get('delta', 'N/A') * 1000:.3f} ms" if "delta" in imu else "")
        if "aBias" in imu:
            ab = imu["aBias"]
            ab_max = THRESHOLDS["accel_bias_max"]
            ab_ok = all(abs(v) <= ab_max for v in ab)
            ab_flag = "" if ab_ok else f"  [!!] 超阈值 (限 ±{ab_max})"
            w(f"  Accel bias   : ({ab[0]:.4f}, {ab[1]:.4f}, {ab[2]:.4f}){ab_flag}")
        if "wBias" in imu:
            wb = imu["wBias"]
            wb_max = THRESHOLDS["gyro_bias_max"]
            wb_ok = all(abs(v) <= wb_max for v in wb)
            wb_flag = "" if wb_ok else f"  [!!] 超阈值 (限 ±{wb_max})"
            w(f"  Gyro bias    : ({wb[0]:.6f}, {wb[1]:.6f}, {wb[2]:.6f}){wb_flag}")

    # 各摄像头时间对齐
    subsection("各摄像头时间对齐")
    for name in sorted(cameras, key=lambda n: cameras[n]["id"]):
        c = cameras[name]
        if c["time_alignment"] is not None:
            w(f"  {name:<18} delta = {c['time_alignment']*1000:.4f} ms")

    # ── 警告信息 ──
    section("警告 & 异常")
    special_checks = log_data.get("special_checks", [])
    xml_missing_checks = xml_missing_checks or []

    # IMU bias 超阈值检查（单目纯视觉模式无 IMU，跳过）
    bias_violations = [] if MONO_MODE else collect_bias_violations(imu)

    if special_checks:
        w("  XRCalib 关键检查命中:")
        for item in special_checks:
            w(f"  CHECK: {item}")

    # 单目纯视觉模式下 IMUNoise 缺失属正常，不作为缺失项展示
    shown_missing = [item for item in xml_missing_checks
                     if not (MONO_MODE and "IMUNoise" in item)]

    if shown_missing:
        if special_checks:
            w()
        w("  XML 必检项缺失:")
        for item in shown_missing:
            w(f"  WARNING: {item}")

    if bias_violations:
        if special_checks or shown_missing:
            w()
        w("  IMU Bias 超阈值:")
        for item in bias_violations:
            w(f"  WARNING: {item}")

    if log_data["warnings"]:
        if special_checks:
            w()
        for warn in log_data["warnings"][:10]:
            w(f"  WARNING: {warn}")
        if len(log_data["warnings"]) > 10:
            w(f"  ... 共 {len(log_data['warnings'])} 条警告")
    elif not special_checks and not shown_missing and not bias_violations:
        w("  无警告")

    # ── 总评 ──
    section("总结 & 建议")

    # 找最弱摄像头
    worst_intrinsic_cam = max(intrin, key=lambda k: intrin[k]["rms"]) if intrin else "N/A"
    worst_intrinsic_rms = intrin[worst_intrinsic_cam]["rms"] if worst_intrinsic_cam in intrin else 0

    worst_det_cam = None
    worst_det_rate = 100
    for cam_name in det:
        d = det[cam_name]
        total_det = sum(v[0] for v in d.values())
        total_all = sum(v[1] for v in d.values())
        rate = (total_det / total_all * 100) if total_all > 0 else 0
        if rate < worst_det_rate:
            worst_det_rate = rate
            worst_det_cam = cam_name

    joint_rms = ext.get("CalibrateIMU-robust-Trajectory-Extrinsics-Intrinsics-Full", {}).get("rms", "N/A")
    full_ext_rms = ext.get("Full-Extrinsics+Intrinsics-Extrinsics", {}).get("rms", "N/A")

    overall, _, _ = resolve_status_and_exit_code(log_data, imu, xml_missing_checks)

    w(f"  总评            : {overall}")
    w(f"  联合标定残差     : {joint_rms:.4f} px" if isinstance(joint_rms, float) else f"  联合标定残差     : {joint_rms}")
    w(f"  内参最弱摄像头   : {worst_intrinsic_cam} ({worst_intrinsic_rms:.4f} px)")
    w(f"  检测率最低摄像头 : {worst_det_cam} ({worst_det_rate:.1f}%)")

    if issues:
        w()
        w("  关注事项:")
        for issue in issues:
            w(f"    - {issue}")

    w()
    return "\n".join(lines)


def build_json_report(device_uid, cameras, imu, log_data, xml_missing_checks, fail_codes, overall):
    """构建与 Rust 端 CalibDetail 结构匹配的 JSON 数据。"""
    import json

    # results.intrinsic
    intrinsic_results = []
    for name in sorted(cameras, key=lambda n: cameras[n]["id"]):
        if name in log_data.get("intrinsic", {}):
            d = log_data["intrinsic"][name]
            lim = intrinsic_rms_limit(name)
            ok = d["rms"] <= lim
            intrinsic_results.append({
                "camera": name,
                "rms": d["rms"],
                "threshold": lim,
                "result": "PASS" if ok else "FAIL",
            })

    # results.extrinsic
    extrinsic_results = []
    ext = log_data.get("extrinsic", {})
    for stage in [
        "CalibrateIMU-robust-biasConstraint-Trajectory-Extrinsics-RSPrior",
        "Full-Extrinsics+Intrinsics-Extrinsics",
        "CalibrateIMU-robust-Trajectory-Extrinsics-Intrinsics-Full",
    ]:
        if stage in ext:
            rms = ext[stage]["rms"]
            if stage == "Full-Extrinsics+Intrinsics-Extrinsics":
                lim = THRESHOLDS["full_extrinsics_intrinsics_rms_max"]
                ok = rms < lim
                extrinsic_results.append({
                    "stage": stage,
                    "rms": rms,
                    "threshold": lim,
                    "strict_less": True,
                    "result": "PASS" if ok else "FAIL",
                })
            else:
                lim = THRESHOLDS["joint_rms"]["acceptable"]
                ok = rms <= lim
                extrinsic_results.append({
                    "stage": stage,
                    "rms": rms,
                    "threshold": lim,
                    "strict_less": False,
                    "result": "PASS" if ok else "FAIL",
                })

    # results.consistency + consistency items（复用 compute_consistency 结果）
    consistency_results = []
    consistency_items = []
    for item in log_data.get("consistency", []):
        consistency_results.append({
            "label": item["label"],
            "fl_diff_pct": item["fl_diff_pct"],
            "pp_shift_str": item["pp_shift_str"],
            "fl_threshold_pct": item["fl_threshold_pct"],
            "result": item["consistency"],
        })
        consistency_items.append({
            "label": item["label"],
            "fl_diff_pct": item["fl_diff_pct"],
            "pp_shift_str": item["pp_shift_str"],
            "fl_threshold_pct": item["fl_threshold_pct"],
            "ok": item["consistency"] == "GOOD",
        })

    # results.imu_bias
    imu_bias_results = []
    if "aBias" in imu:
        ab_max = THRESHOLDS["accel_bias_max"]
        for i, v in enumerate(imu["aBias"]):
            imu_bias_results.append({
                "item": f"Accel bias[{i}]",
                "value": v,
                "threshold": ab_max,
                "result": "PASS" if abs(v) <= ab_max else "FAIL",
            })
    if "wBias" in imu:
        wb_max = THRESHOLDS["gyro_bias_max"]
        for i, v in enumerate(imu["wBias"]):
            imu_bias_results.append({
                "item": f"Gyro bias[{i}]",
                "value": v,
                "threshold": wb_max,
                "result": "PASS" if abs(v) <= wb_max else "FAIL",
            })

    # results.xml_checks（单目纯视觉模式下 IMUNoise 缺失属正常，不计入）
    shown_missing = [item for item in (xml_missing_checks or [])
                     if not (MONO_MODE and "IMUNoise" in item)]
    xml_checks = []
    for item in shown_missing:
        xml_checks.append({
            "item": item,
            "exists": False,
            "result": "FAIL",
        })

    # RGB 双目结果（含判定）
    rgb_stereo_data = log_data.get("rgb_stereo")
    rgb_stereo_json = None
    if rgb_stereo_data is not None:
        judge = THRESHOLDS.get("rgb_stereo_judge", True)
        _, stereo_violations = evaluate_rgb_stereo(rgb_stereo_data)
        rgb_stereo_json = dict(rgb_stereo_data)
        rgb_stereo_json["judge"] = judge
        rgb_stereo_json["violations"] = stereo_violations if judge else []

    return {
        "device_uid": device_uid,
        "cameras": cameras,
        "imu": imu,
        "log_data": log_data,
        "calib_check": log_data.get("calib_check"),
        "rgb_stereo": rgb_stereo_json,
        "consistency": consistency_items,
        "xml_missing_checks": shown_missing,
        "results": {
            "intrinsic": intrinsic_results,
            "extrinsic": extrinsic_results,
            "consistency": consistency_results,
            "imu_bias": imu_bias_results,
            "xml_checks": xml_checks,
        },
        "overall": overall,
        "fail_codes": fail_codes,
    }


# ─────────────────────────── 主入口 ──────────────────────────────────
def main():
    """主函数。

    返回值约定：
    - 0: 正常（PASS）
    - 2: 不正常（存在多项失败）
    - 20: 不正常（内参 RMS 超阈值）
    - 21: 不正常（Full-Extrinsics+Intrinsics-Extrinsics RMS 超阈值）
    - 22: 不正常（联合标定 RMS 超阈值）
    - 23: 不正常（加速度计 bias 超阈值）
    - 24: 不正常（陀螺仪 bias 超阈值）
    - 25: 不正常（缺少 IMUNoise 节点）
    - 26: 不正常（IMUNoise 缺少必填字段）
    - 27: 不正常（检测率低于合格阈值）
    - 28: 不正常（RGB 双目基线距离超阈值）
    - 29: 不正常（RGB 双目基线分量超阈值）
    - 30: 不正常（RGB 双目角度超阈值）
    - 31: 不正常（联合标定第一阶段 RSPrior RMS 超阈值）
    - 32: 不正常（同组相机焦距一致性超阈值）
    - 10: 输入目录不存在
    - 11: 缺少 device_calibration.xml
    - 12: 缺少 Calib.log
    - 13: XML 解析失败
    - 14: Log 解析失败
    - 15: 报告写入失败
    - 19: 其他未分类执行错误
    """
    parser = argparse.ArgumentParser(
        description="VQ920 XR 设备标定结果解析脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 在脚本同目录查找文件（默认）
  python parse_calib.py
  
  # 在指定目录查找文件
  python parse_calib.py --dir ./calib_results
  python parse_calib.py --dir E:/device_calib/batch1
        """
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="指定包含 device_calibration.xml 和 Calib.log 的目录。默认为脚本所在目录"
    )
    parser.add_argument(
        "--json-output",
        action="store_true",
        help="额外生成 JSON 格式报告并输出 JSON_PATH=..."
    )
    parser.add_argument(
        "--detection-rate-threshold",
        type=float,
        default=None,
        help="标定板检测率合格率阈值(%%)。覆盖默认值 20"
    )
    parser.add_argument(
        "--detection-rate-depth-threshold",
        type=float,
        default=None,
        help="depth(TOF) 相机检测率合格线(%%)。覆盖默认值 10"
    )
    # ── RGB 双目阈值（可选，覆盖脚本内置默认值）──
    parser.add_argument("--rgb-baseline-nominal-mm", type=float, default=None, help="RGB 基线距离标称值 mm")
    parser.add_argument("--rgb-baseline-tolerance-mm", type=float, default=None, help="RGB 基线距离公差 ±mm")
    parser.add_argument("--rgb-nominal-bx-mm", type=float, default=None, help="RGB b_x 标称值 mm")
    parser.add_argument("--rgb-nominal-by-mm", type=float, default=None, help="RGB b_y 标称值 mm")
    parser.add_argument("--rgb-nominal-bz-mm", type=float, default=None, help="RGB b_z 标称值 mm")
    parser.add_argument("--rgb-tolerance-bx-mm", type=float, default=None, help="RGB b_x 公差 ±mm")
    parser.add_argument("--rgb-tolerance-by-mm", type=float, default=None, help="RGB b_y 公差 ±mm")
    parser.add_argument("--rgb-tolerance-bz-mm", type=float, default=None, help="RGB b_z 公差 ±mm")
    parser.add_argument("--rgb-principal-axis-max-deg", type=float, default=None, help="双目主轴夹角上限 °")
    parser.add_argument("--rgb-relative-rotation-max-deg", type=float, default=None, help="相对旋转角上限 °")
    parser.add_argument("--rgb-center-ray-max-deg", type=float, default=None, help="中心射线夹角上限 °")
    parser.add_argument("--rgb-stereo-skip", action="store_true", help="完全跳过 RGB 双目（不计算/不展示/不判定）")
    parser.add_argument("--rgb-stereo-no-judge", action="store_true", help="RGB 双目仅展示数值，不判定 PASS/FAIL")
    parser.add_argument("--mono", action="store_true",
                        help="单目纯视觉模式（腕部相机，useImu=false 求解）：跳过 IMU（IMUNoise/bias）判定")
    # ── EGO 模式可调阈值（可选，覆盖脚本内置默认值）──
    parser.add_argument("--intrinsic-rms-rgb", type=float, default=None, help="RGB 相机内参 RMS 合格上限 px（默认 1.3）")
    parser.add_argument("--intrinsic-rms-tracking", type=float, default=None, help="Tracking 相机内参 RMS 合格上限 px（默认 0.5）")
    parser.add_argument("--full-ext-rms-max", type=float, default=None, help="Full-Extrinsics+Intrinsics-Extrinsics RMS 上限 px（默认 0.5）")
    parser.add_argument("--joint-rms-acceptable", type=float, default=None, help="联合标定 RMS 合格上限 px（默认 1.5）")
    parser.add_argument("--accel-bias-max", type=float, default=None, help="加速度计 bias 分量绝对值上限（默认 0.6）")
    parser.add_argument("--gyro-bias-max", type=float, default=None, help="陀螺仪 bias 分量绝对值上限（默认 0.06）")
    args = parser.parse_args()

    # 应用外部传入的检测率阈值（覆盖默认值）
    if args.detection_rate_threshold is not None:
        THRESHOLDS["detection_rate"]["acceptable"] = args.detection_rate_threshold
    # 应用外部传入的 depth(TOF) 相机检测率阈值（覆盖默认值 10）
    if args.detection_rate_depth_threshold is not None:
        THRESHOLDS["detection_rate_depth"] = args.detection_rate_depth_threshold

    # 应用外部传入的 RGB 双目阈值（覆盖默认值）
    _rgb_arg_map = {
        "rgb_baseline_nominal_mm": "rgb_baseline_nominal_mm",
        "rgb_baseline_tolerance_mm": "rgb_baseline_tolerance_mm",
        "rgb_nominal_bx_mm": "rgb_nominal_bx_mm",
        "rgb_nominal_by_mm": "rgb_nominal_by_mm",
        "rgb_nominal_bz_mm": "rgb_nominal_bz_mm",
        "rgb_tolerance_bx_mm": "rgb_tolerance_bx_mm",
        "rgb_tolerance_by_mm": "rgb_tolerance_by_mm",
        "rgb_tolerance_bz_mm": "rgb_tolerance_bz_mm",
        "rgb_principal_axis_max_deg": "rgb_principal_axis_max_deg",
        "rgb_relative_rotation_max_deg": "rgb_relative_rotation_max_deg",
        "rgb_center_ray_max_deg": "rgb_center_ray_max_deg",
    }
    for arg_name, key in _rgb_arg_map.items():
        val = getattr(args, arg_name, None)
        if val is not None:
            THRESHOLDS[key] = val
    if args.rgb_stereo_skip:
        THRESHOLDS["rgb_stereo_show"] = False
    if args.rgb_stereo_no_judge:
        THRESHOLDS["rgb_stereo_judge"] = False
    if args.mono:
        global MONO_MODE
        MONO_MODE = True

    # 应用 EGO 可调阈值（覆盖默认值）
    if args.intrinsic_rms_rgb is not None:
        THRESHOLDS["intrinsic_rms_rgb"] = args.intrinsic_rms_rgb
    if args.intrinsic_rms_tracking is not None:
        THRESHOLDS["intrinsic_rms_tracking"] = args.intrinsic_rms_tracking
    if args.full_ext_rms_max is not None:
        THRESHOLDS["full_extrinsics_intrinsics_rms_max"] = args.full_ext_rms_max
    if args.joint_rms_acceptable is not None:
        THRESHOLDS["joint_rms"]["acceptable"] = args.joint_rms_acceptable
    if args.accel_bias_max is not None:
        THRESHOLDS["accel_bias_max"] = args.accel_bias_max
    if args.gyro_bias_max is not None:
        THRESHOLDS["gyro_bias_max"] = args.gyro_bias_max

    # 确定工作目录
    if args.dir:
        work_dir = os.path.abspath(args.dir)
    else:
        work_dir = os.path.dirname(os.path.abspath(__file__))

    if not os.path.isdir(work_dir):
        print(f"错误: 输入目录不存在 {work_dir}")
        return EXIT_DIR_NOT_FOUND

    xml_path = os.path.join(work_dir, "device_calibration.xml")
    log_path = os.path.join(work_dir, "Calib.log")

    if not os.path.exists(xml_path):
        print(f"错误: 找不到 {xml_path}")
        return EXIT_XML_MISSING
    if not os.path.exists(log_path):
        print(f"错误: 找不到 {log_path}")
        return EXIT_LOG_MISSING

    print(f"解析 XML : {xml_path}")
    try:
        (
            device_uid,
            cameras,
            imu,
            det_from_xml,
            calib_time_xml,
            ar_error_xml,
            xml_missing_checks,
        ) = parse_xml(xml_path)
    except Exception as exc:
        print(f"XML 解析失败: {exc}")
        return EXIT_XML_PARSE_ERROR

    print(f"解析 Log : {log_path}")
    try:
        log_data = parse_log(log_path)
    except Exception as exc:
        print(f"Log 解析失败: {exc}")
        return EXIT_LOG_PARSE_ERROR

    # 解析 RGB 光轴夹角检测记录（GT Calib Check，仅记录不判定）
    log_data["calib_check"] = parse_calib_check_log(work_dir)

    # 计算 RGB 双目几何（基线 + 分量 + 角度）；show=False 时完全跳过
    if THRESHOLDS.get("rgb_stereo_show", True):
        try:
            log_data["rgb_stereo"] = compute_rgb_stereo(cameras)
        except Exception as exc:
            print(f"RGB 双目几何计算失败（非致命）: {exc}")
            log_data["rgb_stereo"] = None
    else:
        log_data["rgb_stereo"] = None

    # 用 XML 注释中的检测率补充 log 中可能缺失的数据
    if det_from_xml and not log_data["detection"]:
        log_data["detection"] = det_from_xml
    if calib_time_xml and not log_data["calibration_time"]:
        log_data["calibration_time"] = calib_time_xml
    if ar_error_xml and not log_data["target_ar_error"]:
        log_data["target_ar_error"] = ar_error_xml

    # 同组一致性评级（判定与报告/JSON 共用；单相机 rig 为空表）
    consistency_results, _ = compute_consistency(cameras)
    log_data["consistency"] = consistency_results

    try:
        report = generate_report(device_uid, cameras, imu, log_data, xml_missing_checks)
        print(report)

        report_path = os.path.join(work_dir, "parsed_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n报告已保存至: {report_path}")
    except OSError as exc:
        print(f"报告写入失败: {exc}")
        return EXIT_REPORT_WRITE_ERROR
    except Exception as exc:
        print(f"执行错误: {exc}")
        return EXIT_UNKNOWN_ERROR

    # 成功执行后按统一规则返回：仅 EXIT_OK 记为 PASS
    overall, fail_codes, exit_code = resolve_status_and_exit_code(log_data, imu, xml_missing_checks)
    print(f"\nCALIB_PARSE_STATUS={overall}")
    if fail_codes:
        print(f"FAIL_CODES={','.join(str(c) for c in fail_codes)}")
    print(f"EXIT_CODE={exit_code}")

    # 生成 JSON 报告（当传入 --json-output 时）
    if args.json_output:
        try:
            json_data = build_json_report(
                device_uid, cameras, imu, log_data,
                xml_missing_checks, fail_codes, overall,
            )
            json_path = os.path.join(work_dir, "calib_parse_report.json")
            with open(json_path, "w", encoding="utf-8") as f:
                import json as _json
                _json.dump(json_data, f, ensure_ascii=False, indent=2)
            print(f"JSON_PATH={json_path}")
        except Exception as exc:
            print(f"JSON 报告生成失败: {exc}")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
