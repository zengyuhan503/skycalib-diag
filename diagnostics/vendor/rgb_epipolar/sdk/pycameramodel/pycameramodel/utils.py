"""
/******************************************************************************
* Copyright (c) 2021 Qualcomm Technologies, Inc.
* All Rights Reserved
* Confidential and Proprietary - Qualcomm Technologies, Inc.
******************************************************************************/
"""

import xml.etree.ElementTree as ET
from math import sqrt, acos


def squared_length(vector) -> float:
    sq_sum = 0
    for element in vector:
        sq_sum += element**2

    return sq_sum


def length(vector) -> float:
    return sqrt(squared_length(vector))


def is_zero(vector) -> bool:
    for element in vector:
        if element != 0:
            return False

    return True


def add(x: list, y: list) -> list:
    if len(x) != len(y):
        raise ValueError("Vectors must be of the same length")
    return [a + b for a, b in zip(x, y)]


def dot(x: list, y: list) -> float:
    return sum([a * b for a, b in zip(x, y)])


def subtract(x: list, y: list) -> list:
    if len(x) != len(y):
        raise ValueError("Vectors must be of the same length")
    return [a - b for a, b in zip(x, y)]


def scale(s: float, y: list) -> list:
    return [s * a for a in y]


def safe_acos(x: float):
    return acos(min(1., x))


def unit(vec: list):
    return scale(1/length(vec), vec)


def project(vec: list):
    return scale(1/vec[-1], vec[0:-1])


def unproject(vec: list):
    return vec + [1.]


def angle_between(x: list, y: list) -> float:
    if len(x) != len(y):
        raise ValueError("Vectors must be of the same length")
    return safe_acos(dot(unit(x), unit(y)))


#  Return real roots for quadratic ax^2 + bx + c = 0.
def solve_quadratic(a: float, b: float, c: float):
    sqr = b**2 - 4 * a * c
    if sqr < 0:
        return []
    else:
        r = sqrt(sqr)
        root1 = (-b - r) / (2 * a)
        if sqr == 0:
            return [root1]
        root2 = (-b + r) / (2 * a)
        return [root1, root2]


def parse_device_calibration(xml_filename: str) -> dict:
    """
    Parse Camera parameters in the given device_calibration.xml.

    Parameters
    ----------
    xml_filename: str

    Returns
    -------
    device_parameters: dict[dict[str, Sequence]]
        Contain camera properties: [principal_point, focal_length, radial_distortion, translation, rowMajorRotationMat].

    """

    def type_conversion(input_value):
        input_value = input_value.rstrip()
        if " " in input_value:
            # Input string is a list of floats.
            list_items = input_value.split(" ")
            if "." in input_value or "e" in input_value:
                output = list(map(float, list_items))
            else:
                output = list(map(int, list_items))
        else:
            try:
                if "." in input_value or "e" in input_value:
                    output = float(input_value)
                else:
                    output = int(input_value)
            except:
                output = input_value

        return output

    device_parameters = {}
    tree = ET.parse(xml_filename)
    root = tree.getroot()
    for camera in root.findall("Camera"):
        cam_name = camera.get("cam_name")
        device_parameters[cam_name] = {}
        for key, value in camera.items():
            device_parameters[cam_name][key] = value
        for cam_category in camera:
            if cam_category.tag == "VignettingCorrection":
                # Ignore this element tag in camera model.
                continue
            for key, value in cam_category.items():
                device_parameters[cam_name][key] = type_conversion(value)
            for cover_model in cam_category:
                if cover_model.tag == "SphericalShell":
                    device_parameters[cam_name]['gg_spherical_shell_params'] = {}
                    for key2, value2 in cover_model.items():
                        device_parameters[cam_name]['gg_spherical_shell_params'][key2] = type_conversion(value2)

    for imuconfig in root.findall("SFConfig"):
        device_parameters["imu_config"] = {}
        imu_primary_id = None
        for stateinit in imuconfig:
            imu_config = {}
            for key, value in stateinit.items():
                imu_config[key] = type_conversion(value)

            imu_id = imu_config.get("imuId")
            if "movingAccelNoise" in imu_config:
                device_parameters[f"imu_config_noise_{imu_id}"] = imu_config
            else:
                device_parameters[f"imu_config_{imu_id}"] = imu_config
                if imu_config.get("isPrimaryImu") == "true":
                    assert (
                        imu_primary_id is None
                    ), f"imu_primary_id({imu_primary_id}) was set already!!!"
                    imu_primary_id = imu_id
        device_parameters["imu_config"] = device_parameters[
            f"imu_config_{imu_primary_id}"
        ]
        device_parameters["imu_config_noise"] = device_parameters.get(
            f"imu_config_noise_{imu_primary_id}"
        )
    return device_parameters
