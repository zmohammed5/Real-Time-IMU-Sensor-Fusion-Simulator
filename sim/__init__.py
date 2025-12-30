"""
Sensor Simulation Module

This module provides comprehensive IMU sensor simulation with:
- 6-DOF rigid body kinematics
- Quaternion-based orientation
- Realistic sensor error models
- Configurable motion profiles
"""

from sim.quaternion import (
    Quaternion,
    quaternion_multiply,
    quaternion_conjugate,
    quaternion_normalize,
    quaternion_derivative,
    quaternion_integrate,
    quaternion_slerp,
    skew_symmetric
)

from sim.noise import (
    NoiseModel,
    GaussianNoise,
    BiasModel,
    ScaleFactorError,
    MisalignmentError,
    IMUSensorModel,
    AccelerometerModel,
    GyroscopeModel,
    MagnetometerModel
)

from sim.motion import (
    RigidBody,
    MotionProfile,
    StationaryMotion,
    CircularMotion,
    SinusoidalMotion,
    CustomMotion,
    MotionSimulator
)

from sim.imu import (
    IMUSensor,
    IMUSimulator
)

__all__ = [
    # Quaternion
    'Quaternion',
    'quaternion_multiply',
    'quaternion_conjugate',
    'quaternion_normalize',
    'quaternion_derivative',
    'quaternion_integrate',
    'quaternion_slerp',
    'skew_symmetric',
    # Noise
    'NoiseModel',
    'GaussianNoise',
    'BiasModel',
    'ScaleFactorError',
    'MisalignmentError',
    'IMUSensorModel',
    'AccelerometerModel',
    'GyroscopeModel',
    'MagnetometerModel',
    # Motion
    'RigidBody',
    'MotionProfile',
    'StationaryMotion',
    'CircularMotion',
    'SinusoidalMotion',
    'CustomMotion',
    'MotionSimulator',
    # IMU
    'IMUSensor',
    'IMUSimulator'
]
