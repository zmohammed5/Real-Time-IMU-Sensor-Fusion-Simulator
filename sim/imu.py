"""
IMU Sensor Simulation

This module simulates a complete 9-DOF IMU system:
- 3-axis accelerometer
- 3-axis gyroscope
- 3-axis magnetometer

Each sensor includes realistic error models:
- Gaussian noise
- Bias drift
- Scale factor errors
- Misalignment
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple
from sim.noise import AccelerometerModel, GyroscopeModel, MagnetometerModel
from sim.motion import MotionSimulator


class IMUSensor:
    """Complete 9-DOF IMU sensor simulation."""

    def __init__(self,
                 motion_simulator: MotionSimulator,
                 seed: Optional[int] = None,
                 config: Optional[Dict[str, Any]] = None):
        """
        Initialize IMU sensor.

        Args:
            motion_simulator: Motion simulator providing true values
            seed: Random seed for reproducibility
            config: Configuration dictionary for sensor parameters
        """
        self.motion_sim = motion_simulator
        self.config = config if config else {}

        # Initialize sensor error models
        self.accel_model = AccelerometerModel(seed=seed)
        self.gyro_model = GyroscopeModel(seed=seed + 1 if seed else None)
        self.mag_model = MagnetometerModel(seed=seed + 2 if seed else None)

        # Sampling parameters
        self.sample_rate = self.config.get('sample_rate', 100.0)  # Hz
        self.dt = 1.0 / self.sample_rate

        # Time tracking
        self.time = 0.0
        self.sample_count = 0

        # Measurement history
        self.history = {
            'time': [],
            'accel': [],
            'gyro': [],
            'mag': [],
            'accel_true': [],
            'gyro_true': [],
            'mag_true': [],
            'accel_bias': [],
            'gyro_bias': [],
            'mag_bias': []
        }

    def read_accelerometer(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read accelerometer measurement.

        Returns:
            (measured_accel, true_accel) in body frame (m/s²)
        """
        # Get true specific force in body frame
        true_accel = self.motion_sim.get_true_acceleration_body()

        # Apply sensor errors
        measured_accel = self.accel_model.measure(true_accel, self.dt)

        return measured_accel, true_accel

    def read_gyroscope(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read gyroscope measurement.

        Returns:
            (measured_gyro, true_gyro) in body frame (rad/s)
        """
        # Get true angular velocity in body frame
        true_gyro = self.motion_sim.get_true_angular_velocity_body()

        # Apply sensor errors
        measured_gyro = self.gyro_model.measure(true_gyro, self.dt)

        return measured_gyro, true_gyro

    def read_magnetometer(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read magnetometer measurement.

        Returns:
            (measured_mag, true_mag) in body frame (μT)
        """
        # Get true magnetic field in body frame
        true_mag = self.motion_sim.get_true_magnetic_field_body()

        # Apply sensor errors
        measured_mag = self.mag_model.measure(true_mag, self.dt)

        return measured_mag, true_mag

    def read_all(self) -> Dict[str, np.ndarray]:
        """
        Read all IMU sensors.

        Returns:
            Dictionary with all measurements and true values
        """
        accel_meas, accel_true = self.read_accelerometer()
        gyro_meas, gyro_true = self.read_gyroscope()
        mag_meas, mag_true = self.read_magnetometer()

        return {
            'accelerometer': accel_meas,
            'gyroscope': gyro_meas,
            'magnetometer': mag_meas,
            'accelerometer_true': accel_true,
            'gyroscope_true': gyro_true,
            'magnetometer_true': mag_true,
            'time': self.time
        }

    def update(self) -> Dict[str, np.ndarray]:
        """
        Update IMU and return measurements.

        This advances the motion simulator and reads all sensors.

        Returns:
            Dictionary with all measurements
        """
        # Advance motion simulation
        self.motion_sim.step(self.dt)

        # Read all sensors
        measurements = self.read_all()

        # Update time and count
        self.time += self.dt
        self.sample_count += 1

        # Store in history
        self.history['time'].append(self.time)
        self.history['accel'].append(measurements['accelerometer'])
        self.history['gyro'].append(measurements['gyroscope'])
        self.history['mag'].append(measurements['magnetometer'])
        self.history['accel_true'].append(measurements['accelerometer_true'])
        self.history['gyro_true'].append(measurements['gyroscope_true'])
        self.history['mag_true'].append(measurements['magnetometer_true'])
        self.history['accel_bias'].append(self.accel_model.get_current_bias())
        self.history['gyro_bias'].append(self.gyro_model.get_current_bias())
        self.history['mag_bias'].append(self.mag_model.get_current_bias())

        return measurements

    def get_current_bias(self) -> Dict[str, np.ndarray]:
        """
        Get current bias values for all sensors.

        Returns:
            Dictionary with bias values
        """
        return {
            'accelerometer': self.accel_model.get_current_bias(),
            'gyroscope': self.gyro_model.get_current_bias(),
            'magnetometer': self.mag_model.get_current_bias()
        }

    def reset_biases(self):
        """Reset all sensor biases to initial values."""
        self.accel_model.reset_bias()
        self.gyro_model.reset_bias()
        self.mag_model.reset_bias()

    def get_history_arrays(self) -> Dict[str, np.ndarray]:
        """
        Get history as numpy arrays.

        Returns:
            Dictionary with history arrays
        """
        return {
            'time': np.array(self.history['time']),
            'accel': np.array(self.history['accel']),
            'gyro': np.array(self.history['gyro']),
            'mag': np.array(self.history['mag']),
            'accel_true': np.array(self.history['accel_true']),
            'gyro_true': np.array(self.history['gyro_true']),
            'mag_true': np.array(self.history['mag_true']),
            'accel_bias': np.array(self.history['accel_bias']),
            'gyro_bias': np.array(self.history['gyro_bias']),
            'mag_bias': np.array(self.history['mag_bias'])
        }

    def clear_history(self):
        """Clear measurement history."""
        for key in self.history:
            self.history[key].clear()

    def reset(self):
        """Reset IMU to initial state."""
        self.time = 0.0
        self.sample_count = 0
        self.reset_biases()
        self.clear_history()

    def get_sample_rate(self) -> float:
        """Get IMU sample rate in Hz."""
        return self.sample_rate

    def get_dt(self) -> float:
        """Get time step in seconds."""
        return self.dt


class IMUSimulator:
    """High-level IMU simulation interface."""

    def __init__(self,
                 motion_simulator: MotionSimulator,
                 sample_rate: float = 100.0,
                 seed: Optional[int] = None):
        """
        Initialize IMU simulator.

        Args:
            motion_simulator: Motion simulator
            sample_rate: IMU sample rate (Hz)
            seed: Random seed
        """
        config = {'sample_rate': sample_rate}
        self.imu = IMUSensor(motion_simulator, seed=seed, config=config)

    def run_simulation(self, duration: float) -> Dict[str, np.ndarray]:
        """
        Run simulation for specified duration.

        Args:
            duration: Simulation duration (seconds)

        Returns:
            Dictionary with complete measurement history
        """
        num_samples = int(duration * self.imu.get_sample_rate())

        for i in range(num_samples):
            self.imu.update()

        return self.imu.get_history_arrays()

    def get_imu(self) -> IMUSensor:
        """Get IMU sensor object."""
        return self.imu

    def get_motion_simulator(self) -> MotionSimulator:
        """Get motion simulator object."""
        return self.imu.motion_sim
