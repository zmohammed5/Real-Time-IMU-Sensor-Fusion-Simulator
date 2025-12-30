"""
Tests for IMU Sensor Simulation

Verifies:
- Sensor error models
- Noise statistics
- Bias drift
- Measurement generation
"""

import unittest
import numpy as np
from sim.noise import GaussianNoise, BiasModel, AccelerometerModel
from sim.motion import MotionSimulator, StationaryMotion
from sim.imu import IMUSensor


class TestNoiseModels(unittest.TestCase):
    """Test noise models."""

    def test_gaussian_noise(self):
        """Test Gaussian noise generation."""
        sigma = 0.1
        noise_model = GaussianNoise(sigma=sigma, seed=42)

        # Generate many samples
        samples = np.array([noise_model.generate((3,)) for _ in range(10000)])

        # Check statistics
        mean = np.mean(samples)
        std = np.std(samples)

        self.assertAlmostEqual(mean, 0, places=1)
        self.assertAlmostEqual(std, sigma, places=1)

    def test_bias_drift(self):
        """Test bias drift model."""
        initial_bias = np.array([0.1, 0.1, 0.1])
        bias_model = BiasModel(
            initial_bias=initial_bias,
            bias_instability=0.001,
            bias_correlation_time=100.0,
            seed=42
        )

        # Update bias over time
        dt = 0.01
        for _ in range(1000):
            bias_model.update(dt)

        # Bias should have drifted from initial value
        current_bias = bias_model.get_bias()
        drift = np.linalg.norm(current_bias - initial_bias)

        # Should have some drift but not too much
        self.assertGreater(drift, 0.01)
        self.assertLess(drift, 1.0)


class TestIMUSensor(unittest.TestCase):
    """Test IMU sensor."""

    def setUp(self):
        """Set up test fixtures."""
        motion_sim = MotionSimulator()
        self.imu = IMUSensor(motion_sim, seed=42)

    def test_sensor_initialization(self):
        """Test sensor initialization."""
        self.assertEqual(self.imu.time, 0.0)
        self.assertEqual(self.imu.sample_count, 0)

    def test_sensor_update(self):
        """Test sensor update."""
        measurements = self.imu.update()

        # Should have all required fields
        self.assertIn('accelerometer', measurements)
        self.assertIn('gyroscope', measurements)
        self.assertIn('magnetometer', measurements)
        self.assertIn('time', measurements)

        # Measurements should be 3D vectors
        self.assertEqual(measurements['accelerometer'].shape, (3,))
        self.assertEqual(measurements['gyroscope'].shape, (3,))
        self.assertEqual(measurements['magnetometer'].shape, (3,))

    def test_stationary_measurements(self):
        """Test measurements for stationary sensor."""
        # Run simulation
        for _ in range(100):
            self.imu.update()

        # Get history
        history = self.imu.get_history_arrays()

        # Accelerometer measures specific force (reaction force)
        # For stationary sensor: R^T * (0 - g) = R^T * [0,0,9.81] = [0,0,9.81] in body frame
        accel_mean = np.mean(history['accel'], axis=0)
        self.assertAlmostEqual(accel_mean[2], 9.81, places=0)

        # Gyroscope should be approximately zero
        gyro_mean = np.mean(history['gyro'], axis=0)
        np.testing.assert_array_almost_equal(gyro_mean, np.zeros(3), decimal=0)

    def test_bias_tracking(self):
        """Test bias tracking over time."""
        # Run simulation
        for _ in range(100):
            self.imu.update()

        history = self.imu.get_history_arrays()

        # Bias should be tracked
        self.assertEqual(history['gyro_bias'].shape[0], 100)
        self.assertEqual(history['accel_bias'].shape[0], 100)

        # Bias should vary over time (random walk)
        gyro_bias_start = history['gyro_bias'][0]
        gyro_bias_end = history['gyro_bias'][-1]

        # Should have some drift
        drift = np.linalg.norm(gyro_bias_end - gyro_bias_start)
        self.assertGreater(drift, 0)


if __name__ == '__main__':
    unittest.main()
