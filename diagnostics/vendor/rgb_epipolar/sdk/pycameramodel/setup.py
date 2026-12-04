"""
/******************************************************************************
* Copyright (c) 2021 Qualcomm Technologies, Inc.
* All Rights Reserved
* Confidential and Proprietary - Qualcomm Technologies, Inc.
******************************************************************************/
"""

from distutils.core import setup
from distutils.extension import Extension

setup(
    name='pycameramodel',
    version='0.1.0',
    packages=['pycameramodel'],
    description='Python implementation of CameraModel which describes and implements basic camera functionality.',
    url='https://omnicast-gitlab.qualcomm.com/cvc/cameramodel/-/tree/feature/OMNI-6633_port_cameramodel_library_to_python',
    author='ssunarjo',
    author_email='ssunarjo@qti.qualcomm.com',
    keywords=['camera', 'computer_vision', 'distortion'],
    install_requires=['numpy']
)
