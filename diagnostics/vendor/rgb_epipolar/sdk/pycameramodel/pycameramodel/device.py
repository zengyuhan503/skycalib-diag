"""
/******************************************************************************
* Copyright (c) 2021 Qualcomm Technologies, Inc.
* All Rights Reserved
* Confidential and Proprietary - Qualcomm Technologies, Inc.
******************************************************************************/
"""

import numpy as np

from pycameramodel.camera_model import CameraModel, GGSphericalShell
from pycameramodel.utils import parse_device_calibration


class Device:
    def __init__(self, device_xml_filename: str):
        device_parameters = parse_device_calibration(device_xml_filename)
        self.cameras = {}
        self.imuconfigs = {}
        self.imuconfig_noises = {}
        for name, parameters in device_parameters.items():
            if "imu" not in name.lower():
                self.cameras[name] = Camera(parameters)
            elif "imu_config_noise" in name.lower():
                self.imuconfig_noises[name] = IMUNoise(parameters)
            elif "imu_config" in name.lower():
                self.imuconfigs[name] = IMU(parameters)

    def available_cameras(self) -> list:
        return list(self.cameras.keys())


class Camera:
    def __init__(self, camera_parameters):
        self.camera_name = camera_parameters['cam_name']
        if 'size' in camera_parameters:
            gg_spherical_shell_params = camera_parameters.get('gg_spherical_shell_params', None)
            if gg_spherical_shell_params is not None and len(gg_spherical_shell_params) == 0: # handling empty dict data
                gg_spherical_shell_params = None
            self.camera_model = CameraModel(
                size=camera_parameters['size'],
                principal_point=camera_parameters['principal_point'],
                focal_length=camera_parameters['focal_length'],
                radial_distortion=camera_parameters['radial_distortion'],
                tangential_distortion=camera_parameters.get('tangential_distortion', [0, 0]),
                center_of_distortion=camera_parameters.get('center_of_distortion', [0, 0]),
                distortion_limit=camera_parameters.get('distortion_limit', 9.0),
                undistortion_limit=camera_parameters.get('undistortion_limit', 9.0),
                model=camera_parameters['model'],
                cover_model=camera_parameters.get('cover_model', "NO_COVER"),
                gg_spherical_shell_params=GGSphericalShell(gg_spherical_shell_params)
                if gg_spherical_shell_params is not None else None,
            )
            self.camera_intrinsics = self.__create_camera_intrinsics(camera_parameters['focal_length'],
                                                                     camera_parameters['principal_point'])
        else:
            self.camera_model = None

        self.camera_extrinsics_lc = {
            'R': np.array(camera_parameters['rowMajorRotationMat']).reshape((3,3)),
            't': np.array(camera_parameters['translation']).reshape((1,3))
        }

        self.delta = camera_parameters.get('delta', 0)

        # Points closer than 1mm can be considered behind the camera (avoids numerical issues projecting points).
        self.MIN_DEPTH = 0.001

    def __create_camera_intrinsics(self, focal_length: list, principal_point: list) -> np.ndarray:
        K = np.eye(3)
        K[0, 0] = focal_length[0]
        K[1, 1] = focal_length[1]
        K[0, 2] = principal_point[0]
        K[1, 2] = principal_point[1]
        return K

    @staticmethod
    def transform(points3d: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Apply SE3 transformation on 3D points based on the given rotation and translation.

        Parameters
        ----------
        points3d: np.ndarray[float, Shape[N, 3]]
            N is the number of points.
        R: np.ndarray[float, Shape[3, 3]]
            Rotation Matrix.
        t: np.ndarray[float, Shape[1, 3]]
            Translation vector.

        Returns
        -------
        points3d: np.ndarray[float, Shape[N, 3]]
            Transformed 3D points.

        """
        if points3d.ndim == 1:
            points3d = np.expand_dims(points3d, 0)

        def is_valid_rotation_matrix(R):
            is_orthonormal = np.allclose(R.dot(R.T), np.identity(R.shape[0], float))
            is_determinant_1 = np.allclose(np.linalg.det(R), 1)
            return is_orthonormal and is_determinant_1

        assert R.shape == (3, 3), f"Shape of R must be (3, 3) but instead it is {R.shape}"
        assert t.shape == (1, 3), f"Shape of t must be (1, 3) but instead it is {t.shape}"
        assert is_valid_rotation_matrix(R), f"R is not a valid rotation matrix: {R}"

        points3d_transformed = R.dot(points3d.T).T + t
        return points3d_transformed

    def transform_reference_to_local(self, points3d_c: np.ndarray) -> np.ndarray:
        """
        Transform the 3D points from HMD reference/camera frame (default left camera) to this camera's local frame.

        Parameters
        ----------
        points3d_c: np.ndarray[float, Shape[N, 3]]
            N is the number of points.

        Returns
        -------
        points3d_l: np.ndarray[float, Shape[N, 3]]
            Projected 3D points in the camera's reference frame.

        """
        if points3d_c.ndim == 1:
            points3d_c = np.expand_dims(points3d_c, 0)

        R_lc = self.camera_extrinsics_lc['R']
        t_lc = self.camera_extrinsics_lc['t']
        points3d_l = self.transform(points3d_c, R_lc, t_lc)

        return points3d_l

    def has_intrinsics(self):
        return self.camera_model is not None

    def project_local_to_pixel(self, points3d_local: np.ndarray) -> np.ndarray:
        """
        Projection 3D points from local to pixel coordinates based on the camera distortion model.

        Parameters
        ----------
        points3d_local: np.ndarray[float, Shape[ N, 3]]
            N is the number of points.

        Returns
        -------
        points2d_pixel: np.ndarray[float, Shape[N, 3]]
            Projected 2D points.

        """
        if points3d_local.ndim == 1:
            points3d_local = np.expand_dims(points3d_local, 0)

        points2d_ideal = self.__project_local_to_ideal(points3d_local)
        points2d_pixel = np.zeros_like(points2d_ideal)
        FAILED_POSITION = np.asarray([float('nan'), float('nan')])
        for point_idx in range(points2d_ideal.shape[0]):
            if points3d_local[point_idx, -1] < self.MIN_DEPTH:
                # If the 3D point is behind the camera with z < MIN_DEPTH, the projection would fail and return None.
                # (-1, -1) is valid 2d reprojection coordinates but is outside camera image. Is this a good compromise
                points2d_pixel[point_idx, :] = FAILED_POSITION
            else:
                point = points2d_ideal[point_idx, :]
                pixels = self.camera_model.try_ideal_to_pixel(point.tolist())
                if pixels is None:
                    points2d_pixel[point_idx, :] = FAILED_POSITION
                else:
                    points2d_pixel[point_idx, :] = pixels

        return points2d_pixel

    def project_reference_to_pixel(self, points3d: np.ndarray) -> np.ndarray:
        """
        Transform the 3D points from HMD reference frame (default left camera) to this camera.
        Projection 3D points from local to pixel coordinates based on the camera distortion model.

        *This is equivalent to the C++ CameraModel function projectCameraToDevicePix.

        Parameters
        ----------
        points3d: np.ndarray[float, Shape[N, 3]]
            N is the number of points.

        Returns
        -------
        points2d_pixel: np.ndarray[float, Shape[N, 3]]
            Projected 2D points.

        """
        if points3d.ndim == 1:
            points3d = np.expand_dims(points3d, 0)

        points3d_local = self.transform_reference_to_local(points3d)
        points2d_pixel = self.project_local_to_pixel(points3d_local)

        return points2d_pixel

    def try_unproject_from_pixel(self, points2d_pixel: np.ndarray, depth: float = 1.0) -> np.ndarray:
        """Unprojecting from pixel to local vector in 3D, scaled by the given depth (z)."""
        assert depth > 0, "Unprojecting to behind the camera does not make sense."

        points2d_ideal = self.camera_model.try_pixel_to_ideal(points2d_pixel.tolist())
        if points2d_ideal is None:
            return None

        points3d_local = np.array(self.__unproject(points2d_ideal)) * depth

        return points3d_local

    def __project_local_to_ideal(self, points3d_local: np.ndarray) -> np.ndarray:
        points2d_ideal = points3d_local[:, :2] / points3d_local[:, -1:]
        return points2d_ideal

    def __unproject(self, vector: list) -> list:
        """Append a 1 to the end of the vector."""
        assert len(vector) > 0
        return vector + [1]


class IMU:
    def __init__(self, imu_parameters):
        if not imu_parameters:
            # If the calibration XML does not contain any IMU data, return None.
            return None
        self.id = imu_parameters.get('imuId') # can be None for legacy input
        self.is_primary = imu_parameters.get('isPrimaryImu') # can be None for legacy input
        self.ombc = imu_parameters['ombc']
        self.tbc = imu_parameters['tbc']
        self.aBias = imu_parameters['aBias']
        self.wBias = imu_parameters['wBias']
        self.ka = imu_parameters['ka']
        self.kg = imu_parameters['kg']
        self.na = imu_parameters.get('na', [0, 0, 0])
        self.ng = imu_parameters.get('ng', [0, 0, 0])
        self.ombg = imu_parameters.get('ombg', [0, 0, 0])
        self.accelDelta = imu_parameters.get('accelDelta', 0)


class IMUNoise:
    def __init__(self, imu_parameters):
        if not imu_parameters:
            # If the calibration XML does not contain any IMU data, return None.
            return None

        self.id = imu_parameters.get('imuId')
        self.accel_noise = imu_parameters['movingAccelNoise']
        self.gyro_noise = imu_parameters['movingGyroNoise']
