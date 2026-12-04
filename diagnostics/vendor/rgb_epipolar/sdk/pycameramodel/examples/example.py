"""
/******************************************************************************
* Copyright (c) 2021 Qualcomm Technologies, Inc.
* All Rights Reserved
* Confidential and Proprietary - Qualcomm Technologies, Inc.
******************************************************************************/
"""

import numpy as np

from pycameramodel.camera_model import CameraModel
from pycameramodel.utils import parse_device_calibration
from pycameramodel.camera_calibration import load_device_calibration
from pycameramodel.device import Device


if __name__ == '__main__':
    device_calib_fpath = 'device_calibration_3camOracle.xml'

    """ ========== Simplest Usage ========== """
    # Example: Create device object with a given device calibration XML file.
    device = Device(device_calib_fpath)
    print(device.available_cameras())

    # Example: Transform and project 3D points using device object.
    points3d_valid = np.array([[0, 0, 5], [1, 1, 1]])
    points3d_invalid = np.array([[0, 0, 0], [1, 1, 0.005]])  # Projecting these invalid points to pixel will fail.
    for cam_name, camera in device.cameras.items():
        print(f'\n********** Testing {cam_name} with valid 3D points **********')
        points3d_valid_local = camera.transform_reference_to_local(points3d_valid)
        print(f"Points3D\n{points3d_valid} \ntransformed to local reference frame as \n{points3d_valid_local}")

        if camera.has_intrinsics():
            points3d_valid_pixel = camera.project_local_to_pixel(points3d_valid_local)
            print(f"\nPoints3D Local\n{points3d_valid_local} \nprojected to pixels as \n{points3d_valid_pixel}")
            # Or you can use this combined function to project directly from reference to pixel:
            points3d_valid_pixel = camera.project_reference_to_pixel(points3d_valid)
            # , which is equivalent to the C++ CameraModel function projectCameraToDevicePix.

        print(f'\n********** Testing {cam_name} with invalid 3D points **********')
        points3d_invalid_local = camera.transform_reference_to_local(points3d_invalid)
        print(f"Points3D\n{points3d_invalid} \ntransformed to local reference frame as \n{points3d_invalid_local}")
        points3d_invalid_pixel = camera.project_local_to_pixel(points3d_invalid_local)
        print(f"\nPoints3D Local\n{points3d_invalid_local} \nprojected to pixels as \n{points3d_invalid_pixel}")

    # Test with the first camera, so we don't use the depth camera (without intrinsics)
    cam_name = list(device.cameras.keys())[0]

    # Example: Getter for specific camera parameter(s).
    focal_length = device.cameras[cam_name].camera_model.focal_length
    print(f'\n********** Testing {cam_name} getter with focal length **********')
    print(f"{cam_name} has focal length: {focal_length}")

    # Example: If you need to transform from another world frame to the reference frame, you can use this function:
    print(f'\n********** Testing SE3 transform function with camera ({cam_name}) **********')
    points3d_transformed_to = device.cameras[cam_name].transform(points3d_valid, R=np.eye(3), t=np.array([[1, 2, 3]]))
    print(f"{points3d_valid} \ngot transformed to \n{points3d_transformed_to}")

    # Example: Unproject from pixel to ideal with depth of 1.
    points3d_local = device.cameras[cam_name].try_unproject_from_pixel(np.array([200, 300]))

    """ ========== Lower Level Functions Usage ========== """
    # Example: Function to parse device calibration XML file.
    device_parameters = parse_device_calibration(device_calib_fpath)

    # Example: Use camera calibration objects to construct camera models for each camera on the device.
    device_calibration = load_device_calibration(device_calib_fpath)

    device_camera_models = {}
    for cam_name, calib in device_calibration.items():
        camera_model = CameraModel()  # Empty CameraModel.
        camera_model.update_camera_calibration(calib)  # Update CameraModel object using CameraCalibration object.
        device_camera_models[cam_name] = camera_model

    # Example: IMU device and parameters.
    print(f'\n********** Testing IMU APIs **********')
    device_imu_configs = {}
    for name, parameters in device.imuconfigs.items():
        device_imu_configs[name] = parameters
        print(f'An example fetch of the ombc parameter: {device_imu_configs[name].ombc}')

    print('\nEnd of example...')


# Use the following opencv function to overlay 2D pixel coordinates on an image.
'''
import cv2
def overlay_2d_points_on_image(img: np.ndarray, points2d: np.ndarray, px_color: tuple = (255, 0, 0)):
    imx = img.copy()
    if len(points2d.shape) == 1:
        points2d = np.expand_dims(points2d, axis=0)  # Now array shape is (1,2).

    for idx in range(points2d.shape[0]):
        imx = cv2.circle(imx, (int(round(points2d[idx, 0])), int(round(points2d[idx, 1]))), 2, px_color, thickness=1)

    return imx
'''
