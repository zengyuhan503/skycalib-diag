"""
/******************************************************************************
* Copyright (c) 2021 Qualcomm Technologies, Inc.
* All Rights Reserved
* Confidential and Proprietary - Qualcomm Technologies, Inc.
******************************************************************************/
"""

from math import sqrt, tan, atan, pi, acos, fabs, sin, cos, asin, isnan
from enum import Enum

from pycameramodel.utils import *


class Ray:
    def __init__(self, p, v):
        self.p=p
        self.v=v


class RayTracer:
    @staticmethod
    def intersect(path: Ray, center: list, diameter: float, r1: float, r2: float):
        # Solve |p+lambda v - center|^2 = diameter^2 for lambda
        # |z+lambda v|^2 = diameter^2
        z = subtract(path.p, center)
        a = dot(path.v, path.v)
        b = 2 * dot(path.v, z)
        c = dot(z, z) - diameter**2
        roots = solve_quadratic(a, b, c)

        # Expect we are fully inside the circle
        if len(roots) != 2:
            raise Exception("Intersecting ray with circle failed")

        # Expect the second root is the positive lambda
        lambda_var = roots[1]
        if lambda_var <= 0:
            raise Exception("Cover intersects ray behind the start point")

        point_on_cover = add(path.p, scale(lambda_var, path.v))
        normal = subtract(point_on_cover, center)
        theta1 = angle_between(path.v, normal)

        tangent = [normal[1], -normal[0]] # Perpendicular to normal to sphere

        # Now calculate the vector between path.v and normal, theta2 rads from normal
        dir = 1 if dot(path.v, tangent) > 0 else -1
        sin_theta2 = dir*(r1/r2)*sin(theta1)
        if fabs(sin_theta2) >= 1: # No reflection (should never happen because of geometry of cover)
            raise Exception("Reflection off cover should not happen")
        theta2 = asin(sin_theta2)
        cos_theta2 = cos(theta2)
        rotated = [cos_theta2*normal[0] + sin_theta2*normal[1], -sin_theta2*normal[0] + cos_theta2*normal[1]]

        if isnan(rotated[0]) or isnan(rotated[1]):
            raise Exception("Intersecting ray with circle failed")

        # Both rays must be the same side of the normal
        d1 = dot(tangent, path.v)
        d2 = dot(tangent, rotated)
        if (d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0):
            # One of these is often zero when the distortion is low near the center
            raise Exception(f"sign({d1}) != sign({d1}). Both rays must be the same side of the normal.")

        return Ray(point_on_cover, rotated)


class DistortionModel(Enum):
    LINEAR = 0
    RADIAL_2_PARAMETERS = 1
    RADIAL_3_PARAMETERS = 2
    RADIAL_6_PARAMETERS = 3
    FISHEYE_1_PARAMETER = 4
    FISHEYE_4_PARAMETERS = 5
    CHEBYSHEV_4_PARAMETERS = 6
    FISHEYE_SPLINE_3 = 7
    FISHEYE_RATIONAL = 8


def max_num_radial_distortion_coeffs(model):
    if model == 'LINEAR':
        return 0
    elif model == 'RADIAL_2_PARAMETERS':
        return 2
    elif model == 'RADIAL_3_PARAMETERS':
        return 3
    elif model == 'RADIAL_6_PARAMETERS':
        return 6
    elif model == 'FISHEYE_1_PARAMETER':
        return 1
    elif model == 'FISHEYE_4_PARAMETERS':
        return 4
    elif model == 'CHEBYSHEV_4_PARAMETERS':
        return 4
    elif model == 'FISHEYE_SPLINE_3':
        return 6
    elif model == 'FISHEYE_RATIONAL':
        return 6
    else:
        raise Exception(f'Distortion model ({model}) is not supported. Only {list(DistortionModel.__members__.keys())}')


class CoverModel(Enum):
    NO_COVER = 0
    GG_SPHERICAL_SHELL_COVER = 1


class GGSphericalShell:
    def __init__(self, params: dict):
        self.center = params['center']
        self.radius = params['radius']
        self.thickness = params['thickness']
        self.refractive_index = params['refractive_index']

    def validate_coeffs(self) -> bool:
        if self.refractive_index < 1 or self.thickness <= 0 or self.radius <= self.thickness / 2:
            print("Cover radius, refractive index and thickness must be positive")
            return False

        innerRadius = self.radius - self.thickness / 2

        if length(self.center) >= innerRadius:
            print("Radius too low: Camera must be inside cover")
            return False

        if self.center[2] > 0:
            printf("Center must be behind the camera, so the camera is inside the cover")
            return False

        return True


class CameraModel:
    def __init__(self, size: list = None, principal_point: list = None, focal_length: list = None,
                 radial_distortion: list = None, tangential_distortion: list = None, center_of_distortion: list = None,
                 distortion_limit: float = None, undistortion_limit: float = None, model: str = None,
                 cover_model: str = "NO_COVER", gg_spherical_shell_params: GGSphericalShell = None):
        self._size = size  # [width, height], same as in the XML.
        self._principal_point = principal_point
        self._focal_length = focal_length
        self._radial_distortion = radial_distortion
        self._tangential_distortion = tangential_distortion
        self._center_of_distortion = center_of_distortion
        self._distortion_limit = distortion_limit
        self._undistortion_limit = undistortion_limit
        self._model = model
        self._cover_model = cover_model
        self._gg_spherical_shell_params = gg_spherical_shell_params
        if distortion_limit:
            self._max_radius_to_distort_sq = distortion_limit**2
        if undistortion_limit:
            self._max_radius_to_undistort_sq = undistortion_limit**2

    def update_camera_calibration(self, camera_calibration):
        self._size = camera_calibration.size
        self._principal_point = camera_calibration.principal_point
        self._focal_length = camera_calibration.focal_length
        self._radial_distortion = camera_calibration.radial_distortion
        self._tangential_distortion = camera_calibration.tangential_distortion
        self._center_of_distortion = camera_calibration.center_of_distortion
        self._distortion_limit = camera_calibration.distortion_limit
        self._undistortion_limit = camera_calibration.undistortion_limit
        self._model = camera_calibration.model
        self._cover_model = camera_calibration.cover_model
        self._gg_spherical_shell_params = camera_calibration.gg_spherical_shell_params
        self._max_radius_to_distort_sq = self._distortion_limit**2
        self._max_radius_to_undistort_sq = self._undistortion_limit**2

    @property
    def size(self) -> list:
        return self._size

    @property
    def principal_point(self) -> list:
        return self._principal_point

    @property
    def focal_length(self) -> list:
        return self._focal_length

    @property
    def radial_distortion_coeffs(self) -> list:
        return self._radial_distortion

    @property
    def tangential_distortion_coeffs(self) -> list:
        return self._tangential_distortion

    @property
    def center_of_distortion(self) -> list:
        return self._center_of_distortion

    @property
    def distortion_limit(self) -> float:
        return self._distortion_limit

    @property
    def undistortion_limit(self) -> float:
        return self._undistortion_limit

    @property
    def radial_distortion_model(self) -> str:
        return self._model

    @property
    def cover_model(self) -> str:
        return self._cover_model

    @property
    def gg_spherical_shell_params(self) -> GGSphericalShell:
        return self._gg_spherical_shell_params

    def validate_coeffs(self) -> bool:
        if self._focal_length[0] <= 0 or self._focal_length[1] <= 0:
            print("Error: Focal length should be positive")
            return False

        if self._size[0] <= 0 or self._size[1] <= 0:
            print("Error: Size must be the image size in pixels")
            return False

        if not (0 < self._principal_point[0] < self._size[0] and 0 < self._principal_point[1] < self._size[1]):
            print("Error: Principal point should be inside the image")
            return False

        max_num_radial_distortion_coeffs_for_model = max_num_radial_distortion_coeffs(self._model)
        for dist_factor in range(max_num_radial_distortion_coeffs_for_model, len(self._radial_distortion)):
            if self._radial_distortion[dist_factor] != 0:
                print(f"Radial distortion vector for model {self._model} must only have at most "
                      f"{max_num_radial_distortion_coeffs_for_model} nonzero coefficients, but index {dist_factor} "
                      f"has nonzero value {self._radial_distortion[dist_factor]}.")
                return False

        if self._model in ['FISHEYE_1_PARAMETER', 'FISHEYE_RATIONAL']:
            omega = self._radial_distortion[0]
            if omega <= 0 or omega >= pi:
                print(f"Omega parameter of 1-param fisheye and rational fisheye models {omega} "
                      f"must be in the range (0, Pi)")
                return False

        if self._model == 'LINEAR':
            if self.has_offcenter_distortion() and not self.has_tangential_distortion():
                print(f"LINEAR model with no distortion should not have offcenter distortion "
                      f"{self.center_of_distortion[0]} {self.center_of_distortion[1]}")
                return False

        if self.cover_model == "GG_SPHERICAL_SHELL_COVER":
            if self.gg_spherical_shell_params is None:
                print("Cover model is Spherical Shell, but Spherical Shell parameters are not provided")
                return False
            if not self.gg_spherical_shell_params.validate_coeffs():
                return False

        elif self.cover_model == "NO_COVER":
            if self.gg_spherical_shell_params is not None:
                print("Cover model is NO_COVER, but Spherical Shell parameters are provided")
                return False

        else:
            print(f"Unsupported cover model: {self.cover_model}")
            return False

        return True

    def try_ideal_to_pixel(self, ideal: list) -> list:
        vec_dim = len(ideal)
        centered_ideal = [ideal[i] - self._center_of_distortion[i] for i in range(vec_dim)]
        radius_sq = squared_length(centered_ideal)

        if radius_sq >= self._max_radius_to_distort_sq:
            return None

        ideal_distorted = self.__distort_point(ideal, self.has_tangential_distortion())
        vec_dim = len(ideal_distorted)
        pixel = [self._focal_length[i]*ideal_distorted[i] + self._principal_point[i] for i in range(vec_dim)]

        return pixel

    def try_pixel_to_ideal(self, pixel: list) -> list:
        vec_dim = len(pixel)
        distorted_ideal = [(pixel[i] - self._principal_point[i]) / self._focal_length[i] for i in range(vec_dim)]
        radius_sq = squared_length(distorted_ideal)
        if radius_sq >= self._max_radius_to_undistort_sq:
            return None  # Distorted point is outside the range where undistortion is valid.

        if self.has_tangential_distortion():
            ideal = self.__undistort_radial_and_tangential(distorted_ideal)
        else:
            ideal = self.__undistort_radial(distorted_ideal)

        return self.__curved_window_undistort(ideal)

    def __undistort_radial(self, distorted_centered_ideal: list) -> list:
        undistortion_factor = self.__undistortion_factor(squared_length(distorted_centered_ideal))
        centered_ideal = [undistortion_factor*dci for dci in distorted_centered_ideal]
        vec_dim = len(centered_ideal)
        ideal = [centered_ideal[i] + self._center_of_distortion[i] for i in range(vec_dim)]
        return ideal

    def __distortion_factor(self, r2: float) -> float:
        if self._model == 'LINEAR':
            return 1
        elif self._model in ['RADIAL_2_PARAMETERS', 'RADIAL_3_PARAMETERS', 'RADIAL_6_PARAMETERS']:
            return self.__distort_radial(r2)
        elif self._model == 'FISHEYE_1_PARAMETER':
            return self.__distort_1_param_fisheye(r2)
        elif self._model == 'FISHEYE_4_PARAMETERS':
            return self.__distort_4_param_fisheye(r2)
        elif self._model == 'CHEBYSHEV_4_PARAMETERS':
            return self.__distort_4_param_fisheye_chebyshev(r2)
        elif self._model == 'FISHEYE_SPLINE_3':
            return self.__distort_fisheye_spline(r2, 3)
        elif self._model == 'FISHEYE_RATIONAL':
            return self.__distort_fisheye_rational(r2)
        else:
            raise Exception(f'Distortion model ({self._model}) not implemented.')

    def __undistortion_factor(self, r2: float) -> float:
        if self._model == 'LINEAR':
            return 1
        elif self._model in ['RADIAL_2_PARAMETERS', 'RADIAL_3_PARAMETERS', 'RADIAL_6_PARAMETERS', 'FISHEYE_4_PARAMETERS',
                             'CHEBYSHEV_4_PARAMETERS', 'FISHEYE_SPLINE_3', 'FISHEYE_RATIONAL']:
            return self.__undistort_iterative(r2)
        elif self._model == 'FISHEYE_1_PARAMETER':
            return self.__undistort_1_param_fisheye(r2)
        else:
            raise Exception(f'Undistortion model ({self._model}) not implemented.')

    def get_max_radius_to_distort(self) -> float:
        return self._distortion_limit

    def get_max_radius_to_undistort(self) -> float:
        return self._undistortion_limit

    def has_tangential_distortion(self) -> bool:
        return not is_zero(self._tangential_distortion)

    def has_offcenter_distortion(self) -> bool:
        return not is_zero(self._center_of_distortion)

    def has_curved_cover(self) -> bool:
        return self._cover_model != "NO_COVER"

    def tangential_distortion_correction(self, centered_ideal: list) -> list:
        p1, p2 = self._tangential_distortion
        x2 = centered_ideal[0]**2
        y2 = centered_ideal[1]**2
        r2 = x2 + y2
        twoxy = 2*centered_ideal[0]*centered_ideal[1]
        dx = p1*twoxy + p2*(r2 + 2*x2)
        dy = p1*(r2 + 2*y2) + p2*twoxy
        return [dx, dy]

    def __gg_spherical_shell_cover_distort(self, ray: list):
        # Find distorted_ray s.t.__gg_spherical_shell_cover_undistort(distorted_ray) = ray
        distorted_ray = ray

        for iter in range(0, 50): # usually a couple is enough but sometimes we need more
            x = self.__gg_spherical_shell_cover_undistort(distorted_ray)
            diff = subtract(x, ray)
            distorted_ray = subtract(distorted_ray, diff)
            if squared_length(diff) < 1e-12:
                break

        return distorted_ray


    def __trace_ray(self, phi: float):
        path = [Ray([0, 0], [sin(phi), cos(phi)])]
        params = self.gg_spherical_shell_params
        center = [0, -length(params.center)]

        path.append(
            RayTracer.intersect(path[-1], center,
                                params.radius - params.thickness / 2,
                                1, params.refractive_index))
        path.append(
            RayTracer.intersect(path[-1], center,
                                params.radius + params.thickness / 2,
                                params.refractive_index, 1))

        return path

    def __ideal_to_theta1(self, ray_dir: list):
        f_dir = scale(-1, unit(self.gg_spherical_shell_params.center))
        cos_phi = dot(f_dir, ray_dir)
        r = subtract(f_dir, ray_dir)
        s = unit(subtract(r, scale(dot(r, ray_dir), ray_dir)))
        if fabs(dot(s, ray_dir)) >= 1e-5:
            raise Exception("s should be perpendicular to ray_dir")
        return cos_phi, s

    def __gg_spherical_shell_cover_undistort(self, ideal: list):
        ray_dir = unit(unproject(ideal))
        cos_phi, s = self.__ideal_to_theta1(ray_dir)
        path = self.__trace_ray(safe_acos(cos_phi))
        final_ray = path[-1]
        orig_2d = unit(path[0].v)

        # point on ray with distance about 1 from camera (exactly 1 from curved surface)
        new_2d = add(final_ray.p, unit(final_ray.v))
        new_2d_normalized = unit(new_2d)

        # distance in 2D between distorted and undistorted rays at distance 1m == distance in 3D
        offset_length = length(subtract(new_2d_normalized, orig_2d))
        X = add(ray_dir, scale(offset_length, s))
        return project(X)

    def __curved_window_distort(self, ideal: list):
        if self._cover_model == "NO_COVER":
            return ideal
        elif self._cover_model == "GG_SPHERICAL_SHELL_COVER":
            return self.__gg_spherical_shell_cover_distort(ideal)
        else:
            raise Exception(f'Cover model ({self._cover_model}) not implemented.')

    def __curved_window_undistort(self, ideal: list):
        if self._cover_model == "NO_COVER":
            return ideal
        elif self._cover_model == "GG_SPHERICAL_SHELL_COVER":
            return self.__gg_spherical_shell_cover_undistort(ideal)
        else:
            raise Exception(f'Cover model ({self._cover_model}) not implemented.')

    def __distort_point(self, ideal: list, has_td: bool) -> list:
        vec_dim = len(ideal)
        centered_ideal = subtract(self.__curved_window_distort(ideal), self._center_of_distortion)

        kr = self.__distortion_factor(squared_length(centered_ideal))
        result = [kr*ci for ci in centered_ideal]

        if has_td:
            tangential_correction = self.tangential_distortion_correction(centered_ideal)
            result[0] += tangential_correction[0]
            result[1] += tangential_correction[1]

        return result

    def __undistort_radial_and_tangential(self, distorted: list) -> list:
        t = [0, 0]
        centered_ideal = [0, 0]
        vec_dim = len(centered_ideal)

        for idx in range(10):
            distorted_delta = [distorted[i] - t[i] for i in range(vec_dim)]
            kr = self.__undistortion_factor(min(squared_length(distorted_delta), self._max_radius_to_undistort_sq))
            last_ideal = centered_ideal
            centered_ideal = [kr*dd for dd in distorted_delta]

            centered_ideal_delta = [last_ideal[i] - centered_ideal[i] for i in range(vec_dim)]
            if idx > 0 and squared_length(centered_ideal_delta) < 1e-10:
                break

            t = self.tangential_distortion_correction(centered_ideal)

        ideal = [centered_ideal[i] + self._center_of_distortion[i] for i in range(vec_dim)]
        return ideal

    def __distort_radial(self, r2: float) -> float:
        r4 = r2*r2
        r6 = r2*r4
        numerator = 1 + self._radial_distortion[0]*r2 + self._radial_distortion[1]*r4 + self._radial_distortion[2]*r6
        denominator = 1 + self._radial_distortion[3]*r2 + self._radial_distortion[4]*r4 + self._radial_distortion[5]*r6
        return numerator / denominator

    def __undistort_iterative(self, r2_distorted: float) -> float:
        r2_ideal = r2_distorted
        k_radial_prev = -1  # Track distortion from previous iteration to check convergence.
        inv_k_radial = 0  # Find inv_k_radial s.t. inv_k_radial * r2_distorted = r2_ideal
        for i in range(200):
            k_radial = self.__distortion_factor(r2_ideal)
            inv_k_radial = 1/k_radial
            r2_ideal = min(r2_distorted*(inv_k_radial**2), self._max_radius_to_distort_sq)
            if i > 0 and abs(k_radial_prev*inv_k_radial - 1) < 1e-6:
                break
            k_radial_prev = k_radial

        return inv_k_radial

    def __undistort_1_param_fisheye(self, r2: float) -> float:
        omega = self._radial_distortion[0]
        tan_omega2_2 = tan(omega/2)*2
        if r2 < 1e-4:
            return (omega + r2*pow(omega, 3)/3) / tan_omega2_2
        else:
            r = sqrt(r2)
            return tan(r*omega) / (tan_omega2_2*r)

    def __distort_4_param_fisheye(self, r2: float) -> float:
        small_value_approx = r2 < 1e-4

        if small_value_approx:
            theta2 = r2
        else:
            r = sqrt(r2)
            theta = atan(r)
            theta2 = theta * theta

        theta4 = theta2 * theta2
        theta6 = theta4 * theta2
        theta8 = theta6 * theta2

        poly = 1 + self._radial_distortion[0] * theta2 + self._radial_distortion[1] * theta4 \
                  + self._radial_distortion[2] * theta6 + self._radial_distortion[3] * theta8

        if small_value_approx:
            return poly - r2/3
        else:
            return theta * poly / r
    
    def __distort_fisheye_spline(self, r2, SEGMENTS):
        bin_width_inv = 2*SEGMENTS/pi  # Evenly divide the interval from 0-90 degrees
        if r2 < 1e-4:
            v1 = self._radial_distortion[0] + 1
            d1 = self._radial_distortion[1]
            coeff = bin_width_inv**2 * (3*v1 - d1 - 3) - 1/3
            return 1 + coeff * r2  # Limit as r->0

        r = sqrt(r2)
        theta = atan(r)
    
        bin = min(int(theta*bin_width_inv), SEGMENTS-1)  # min in case we extend the model to go beyond 90 degrees (in which case t can go >1)
        t = theta*bin_width_inv - bin
        v0 = (self._radial_distortion[2*(bin-1)] + 1) if bin > 0 else 1
        d0 = self._radial_distortion[2*(bin-1) + 1] if bin > 0 else 0
        v1 = self._radial_distortion[2*bin] + 1
        d1 = self._radial_distortion[2*bin + 1]
    
        t2=t**2
        t3 = t2*t
        h00 = 2*t3 - 3*t2 + 1
        h01 = -2*t3 + 3*t2
        h10 = t3 - 2*t2 + t
        h11 = t3 - t2
    
        poly = h00*v0 + h10*d0 + h01*v1 + h11*d1
    
        return theta * poly / r

    def __distort_4_param_fisheye_chebyshev(self, r2: float) -> float:
        small_value_approx = r2 < 1e-4

        if small_value_approx:
            theta2 = r2
        else:
            r = sqrt(r2)
            theta = atan(r)
            theta2 = theta * theta

        CHEBYSHEV_DISTORTION_INPUT_SCALING_FACTOR = 1 / 1.75

        theta_range_2 = theta2 * CHEBYSHEV_DISTORTION_INPUT_SCALING_FACTOR**2

        theta_range_4 = theta_range_2 * theta_range_2
        theta_range_6 = theta_range_2 * theta_range_4
        theta_range_8 = theta_range_4 * theta_range_4

        chebyshev_polynomial = [0]*4  # Chebyshev polynomial basis value

        # C_2(x) + 1 = 2x2
        chebyshev_polynomial[0] = 2 * theta_range_2

        # C_4(x) - 1 = 8x4 - 8x2
        chebyshev_polynomial[1] = 8 * theta_range_4 - 8 * theta_range_2

        # C_6(x) + 1 = 32x6 - 48x4 + 18x2
        chebyshev_polynomial[2] = 32 * theta_range_6 - 48 * theta_range_4 + 18 * theta_range_2

        # C_8(x) - 1 = 128x8 - 256x6 + 160x4 - 32x2
        chebyshev_polynomial[3] = 128 * theta_range_8 - 256 * theta_range_6 + 160 * theta_range_4 - 32 * theta_range_2

        # Poly = 1 + (r0 - r1 + r2 - r3) + r0 * C_2(x) + r1 * C_4(x) + r2 * C_6(x) + r3 * C_8(x)
        poly = 1 + \
            (self._radial_distortion[0] * chebyshev_polynomial[0]) + \
            (self._radial_distortion[1] * chebyshev_polynomial[1]) + \
            (self._radial_distortion[2] * chebyshev_polynomial[2]) + \
            (self._radial_distortion[3] * chebyshev_polynomial[3])

        if small_value_approx:
            return poly - r2/3
        else:
            return theta * poly / r

    def __distort_1_param_fisheye(self, r2: float) -> float:
        omega = max(self._radial_distortion[0], 1e-4)
        if r2 < 1e-4:
            T = tan(omega/2)
            return (2*T - (8/3)*r2*pow(T, 3)) / omega

        else:
            r = sqrt(r2)
            coeff = atan(2*r*tan(omega/2)) / omega
            return coeff / r

    def __distort_fisheye_rational(self, u2: float) -> float:
        omega = max(self._radial_distortion[0], 1e-4)
        eps = 1e-5

        c1 = self._radial_distortion[1]
        c2 = self._radial_distortion[2]
        c3 = self._radial_distortion[3]
        c4 = self._radial_distortion[4]
        c5 = self._radial_distortion[5]

        T = tan(omega / 2)

        if u2 < eps:
            return 2 * T / omega - 2 * c2 * T**2 * u2

        u = sqrt(u2)

        r = atan(2*u*T) / omega

        return r * (1 + (c1 + c4*r)*r) / (u * (1 + (c2 + (c3 + c5 * r)*r)*r))


def translate_calibration(source_calibration: CameraModel, target_resolution_width: int, target_resolution_height: int,
                          crop_left: int, crop_right: int, crop_top: int, crop_bottom: int) -> CameraModel:
    """
    Convert from a calibration done at one resolution (sourceCalibration) to one for the same camera at a different
    resolution (targetCalibration).

    Use this when sensor settings or binning settings change.

    source_calibration must be for an image with no cropping (cropLeft == cropRight == cropTop == cropBottom == 0)

    Translating a calibration or changing sensor settings invalidates any rolling shutter linetime, and changing sensor
    settings invalidates the camera-to-IMU timestamp offset ('delta')

    Parameters
    ----------
    source_calibration
    target_resolution_width:
        image width after cropping, in pixels.
    target_resolution_height
        image height after cropping, in pixels.
    crop_left:
        pixel distance from left edge in the target image.
    crop_right
        pixel distance from right edge in the target image.
    crop_top
        pixel distance from top edge in the target image.
    crop_bottom
        pixel distance from bottom edge in the target image.

    Returns
    -------
    target_calibration

    """
    target_full_width = target_resolution_width + crop_left + crop_right
    target_full_height = target_resolution_height + crop_top + crop_bottom

    scale_x = target_full_width / source_calibration.size[0]
    scale_y = target_full_height / source_calibration.size[1]

    if scale_x <= 0 or scale_y <= 0:
        print(f"Cannot translate calibration. Impossible scale factor. scaleX={scale_x}, scaleY={scale_y}")
        return None

    if abs(scale_x - scale_y) > 1e-4:
        # Technically this is ok, but the x and y focal lengths will be different for source and/or target Calibration.
        # In practice, this should detect when users call the function incorrectly.
        print(f"Cannot translate calibration. Aspect ratio must remain unchanged (scaleX={scale_x} is not equal to "
              f"scaleY={scale_y})")
        return None

    target_calibration = CameraModel(
        size=[target_resolution_width, target_resolution_height],
        principal_point=[source_calibration.principal_point[0]*scale_x - crop_left,
                         source_calibration.principal_point[1]*scale_y - crop_top],
        focal_length=[source_calibration.focal_length[0]*scale_x, source_calibration.focal_length[1]*scale_y],
        radial_distortion=source_calibration.radial_distortion_coeffs,
        tangential_distortion=source_calibration.tangential_distortion_coeffs,
        center_of_distortion=source_calibration.center_of_distortion,
        distortion_limit=source_calibration.distortion_limit,
        undistortion_limit=source_calibration.undistortion_limit,
        model=source_calibration.radial_distortion_model,
        cover_model=source_calibration.cover_model,
        gg_spherical_shell_params=source_calibration.gg_spherical_shell_params
    )

    if target_calibration.validate_coeffs():
        return target_calibration
    else:
        return None
