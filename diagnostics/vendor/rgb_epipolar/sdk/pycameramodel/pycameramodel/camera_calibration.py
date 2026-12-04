"""
/******************************************************************************
* Copyright (c) 2021 Qualcomm Technologies, Inc.
* All Rights Reserved
* Confidential and Proprietary - Qualcomm Technologies, Inc.
******************************************************************************/
"""

from pycameramodel.utils import parse_device_calibration


class CameraCalibration:
    def __init__(self, size, principal_point, focal_length, radial_distortion, tangential_distortion,
                 center_of_distortion, distortion_limit, undistortion_limit, model, cover_model,
                 gg_spherical_shell_params):
        self.size = size
        self.principal_point = principal_point
        self.focal_length = focal_length
        self.radial_distortion = radial_distortion
        self.tangential_distortion = tangential_distortion
        self.center_of_distortion = center_of_distortion
        self.distortion_limit = distortion_limit
        self.undistortion_limit = undistortion_limit
        self.model = model
        self.cover_model = cover_model
        self.gg_spherical_shell_params = gg_spherical_shell_params


def load_device_calibration(calibration_filepath):
    device_parameters = parse_device_calibration(calibration_filepath)
    device_calibration = {}
    for device, params in device_parameters.items():
        if "imu" not in device.lower() and 'size' in params:
            device_calibration[device] = CameraCalibration(
                params['size'], params['principal_point'], params['focal_length'], params['radial_distortion'],
                params.get('tangential_distortion', [0, 0]),
                params.get('center_of_distortion', [0, 0]),
                params.get('distortion_limit', 9.0),
                params.get('undistortion_limit', 9.0),
                params['model'],
                params.get('cover_model', "NO_COVER"),
                params.get('gg_spherical_shell_params', None)
            )

    return device_calibration
