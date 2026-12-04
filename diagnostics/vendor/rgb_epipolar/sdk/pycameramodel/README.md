pycameramodel
=====

Python implementation of CameraModel. This package implements basic camera functionality and provides API for reading 
Qualcomm's calibration, converting between pixel coordinates and ideal (normalized) coordinated, 
i.e. distortion and undistortion, for all the models we support.

# Installation
Go to root directory `pycameramodel` and run `pip install .`

To uninstall, run `pip uninstall pycameramodel `

# Usage
See [examples/example.py](examples/example.py)

This script contains examples of using:

- CameraModel class
- CameraCalibration class
- Device class
- Parsing device calibration XML files
- Transform and project 3D points using Device and CameraModel

# Tests

## TeamCity
`https://omni-bld-tc01:8543/buildConfiguration/OmnicastTree_Cvc_Sandbox_PyCameraModelTest`

Omnicast Tree / CVC / Unit Tests / PyCameraModelTest

## Local
`cd tests`

`pytest`

If you want to debug through a particular test function, you can change the 'main' section at the end of the 
`test_camera_model.py` script and run it to invoke different test functions.