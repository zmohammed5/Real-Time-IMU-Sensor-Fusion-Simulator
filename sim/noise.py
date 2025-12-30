"""
Sensor Error and Noise Models

This module implements realistic sensor error models including:
- Gaussian white noise
- Bias drift (random walk)
- Scale factor errors
- Misalignment errors
- Temperature effects (optional)

Mathematical Models:
- Measurement: z = (I + M) * S * (x_true + b + n)
  where:
    M: Misalignment matrix
    S: Scale factor matrix
    b: Bias vector (random walk)
    n: White noise (Gaussian)
"""

import numpy as np
from typing import Optional, Dict, Any


class NoiseModel:
    """Base class for sensor noise models."""

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize noise model.

        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.RandomState(seed)

    def generate(self, shape: tuple) -> np.ndarray:
        """
        Generate noise sample.

        Args:
            shape: Shape of noise array

        Returns:
            Noise sample
        """
        raise NotImplementedError


class GaussianNoise(NoiseModel):
    """Gaussian white noise model."""

    def __init__(self, sigma: float, seed: Optional[int] = None):
        """
        Initialize Gaussian noise.

        Args:
            sigma: Standard deviation
            seed: Random seed
        """
        super().__init__(seed)
        self.sigma = sigma

    def generate(self, shape: tuple = (3,)) -> np.ndarray:
        """Generate Gaussian noise sample."""
        return self.rng.normal(0, self.sigma, shape)


class BiasModel:
    """Random walk bias drift model."""

    def __init__(self,
                 initial_bias: np.ndarray,
                 bias_instability: float,
                 bias_correlation_time: float = 100.0,
                 seed: Optional[int] = None):
        """
        Initialize bias model.

        Args:
            initial_bias: Initial bias vector
            bias_instability: Bias instability (random walk coefficient)
            bias_correlation_time: Time constant for bias correlation (s)
            seed: Random seed
        """
        self.bias = np.array(initial_bias, dtype=np.float64)
        self.bias_instability = bias_instability
        self.tau = bias_correlation_time
        self.rng = np.random.RandomState(seed)

    def update(self, dt: float) -> np.ndarray:
        """
        Update bias using random walk model.

        Model: db/dt = -b/τ + w(t)
        where w(t) is white noise with intensity σ²

        Args:
            dt: Time step (s)

        Returns:
            Current bias
        """
        # First-order Gauss-Markov process
        noise = self.rng.normal(0, self.bias_instability * np.sqrt(dt), self.bias.shape)
        self.bias = self.bias * np.exp(-dt / self.tau) + noise
        return self.bias

    def get_bias(self) -> np.ndarray:
        """Get current bias value."""
        return self.bias

    def reset(self, bias: Optional[np.ndarray] = None):
        """Reset bias to initial or specified value."""
        if bias is not None:
            self.bias = np.array(bias, dtype=np.float64)
        else:
            self.bias = np.zeros_like(self.bias)


class ScaleFactorError:
    """Scale factor error model."""

    def __init__(self, scale_error_ppm: float = 100.0, seed: Optional[int] = None):
        """
        Initialize scale factor error.

        Args:
            scale_error_ppm: Scale factor error in parts per million
            seed: Random seed
        """
        self.rng = np.random.RandomState(seed)
        # Convert ppm to fraction
        scale_fraction = scale_error_ppm / 1e6

        # Generate random scale factors for each axis
        self.scale_factors = 1.0 + self.rng.uniform(
            -scale_fraction, scale_fraction, (3,)
        )

    def apply(self, measurement: np.ndarray) -> np.ndarray:
        """
        Apply scale factor error to measurement.

        Args:
            measurement: Input measurement

        Returns:
            Scaled measurement
        """
        return measurement * self.scale_factors


class MisalignmentError:
    """Sensor misalignment error model."""

    def __init__(self, max_angle_deg: float = 0.5, seed: Optional[int] = None):
        """
        Initialize misalignment error.

        Args:
            max_angle_deg: Maximum misalignment angle in degrees
            seed: Random seed
        """
        self.rng = np.random.RandomState(seed)

        # Generate small random rotation angles for each axis
        max_angle_rad = np.deg2rad(max_angle_deg)
        angles = self.rng.uniform(-max_angle_rad, max_angle_rad, (3,))

        # Create misalignment matrix (small angle approximation)
        # M ≈ I + [θ]× where [θ]× is skew-symmetric matrix
        self.misalignment_matrix = np.eye(3) + np.array([
            [0, -angles[2], angles[1]],
            [angles[2], 0, -angles[0]],
            [-angles[1], angles[0], 0]
        ])

    def apply(self, measurement: np.ndarray) -> np.ndarray:
        """
        Apply misalignment to measurement.

        Args:
            measurement: Input measurement

        Returns:
            Misaligned measurement
        """
        return self.misalignment_matrix @ measurement


class IMUSensorModel:
    """Complete IMU sensor error model combining all error sources."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize IMU sensor model.

        Args:
            config: Configuration dictionary with error parameters
        """
        seed = config.get('seed', None)

        # Gaussian noise
        self.noise_model = GaussianNoise(
            sigma=config.get('noise_sigma', 0.01),
            seed=seed
        )

        # Bias drift
        initial_bias = config.get('initial_bias', np.zeros(3))
        self.bias_model = BiasModel(
            initial_bias=initial_bias,
            bias_instability=config.get('bias_instability', 0.0001),
            bias_correlation_time=config.get('bias_correlation_time', 100.0),
            seed=seed
        )

        # Scale factor error
        self.scale_error = ScaleFactorError(
            scale_error_ppm=config.get('scale_error_ppm', 100.0),
            seed=seed
        )

        # Misalignment error
        self.misalignment = MisalignmentError(
            max_angle_deg=config.get('misalignment_deg', 0.5),
            seed=seed
        )

        self.enable_bias = config.get('enable_bias', True)
        self.enable_scale = config.get('enable_scale', True)
        self.enable_misalignment = config.get('enable_misalignment', True)

    def measure(self, true_value: np.ndarray, dt: float) -> np.ndarray:
        """
        Generate sensor measurement with all error sources.

        Model: z = M * S * (x_true + b + n)

        Args:
            true_value: True physical quantity
            dt: Time step for bias update

        Returns:
            Corrupted measurement
        """
        # Start with true value
        measurement = true_value.copy()

        # Add bias drift
        if self.enable_bias:
            bias = self.bias_model.update(dt)
            measurement = measurement + bias

        # Add white noise
        noise = self.noise_model.generate(measurement.shape)
        measurement = measurement + noise

        # Apply scale factor error
        if self.enable_scale:
            measurement = self.scale_error.apply(measurement)

        # Apply misalignment
        if self.enable_misalignment:
            measurement = self.misalignment.apply(measurement)

        return measurement

    def get_current_bias(self) -> np.ndarray:
        """Get current bias value."""
        return self.bias_model.get_bias()

    def reset_bias(self, bias: Optional[np.ndarray] = None):
        """Reset bias to initial or specified value."""
        self.bias_model.reset(bias)


class AccelerometerModel(IMUSensorModel):
    """Accelerometer sensor model with typical error characteristics."""

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize accelerometer model.

        Typical specifications for MEMS accelerometer:
        - Noise density: 100 μg/√Hz
        - Bias instability: 10 μg
        - Scale factor error: 100 ppm
        """
        config = {
            'noise_sigma': 0.01,  # m/s² (≈ 1 mg)
            'bias_instability': 0.0001,  # m/s² (≈ 10 μg)
            'bias_correlation_time': 100.0,  # seconds
            'scale_error_ppm': 100.0,
            'misalignment_deg': 0.5,
            'initial_bias': np.random.randn(3) * 0.01,
            'seed': seed,
            'enable_bias': True,
            'enable_scale': True,
            'enable_misalignment': True
        }
        super().__init__(config)


class GyroscopeModel(IMUSensorModel):
    """Gyroscope sensor model with typical error characteristics."""

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize gyroscope model.

        Typical specifications for MEMS gyroscope:
        - Noise density: 0.01 °/s/√Hz
        - Bias instability: 10 °/h
        - Scale factor error: 50 ppm
        """
        config = {
            'noise_sigma': np.deg2rad(0.1),  # rad/s (≈ 0.1 °/s)
            'bias_instability': np.deg2rad(10.0 / 3600.0),  # rad/s (10 °/h)
            'bias_correlation_time': 100.0,
            'scale_error_ppm': 50.0,
            'misalignment_deg': 0.3,
            'initial_bias': np.random.randn(3) * np.deg2rad(0.5),
            'seed': seed,
            'enable_bias': True,
            'enable_scale': True,
            'enable_misalignment': True
        }
        super().__init__(config)


class MagnetometerModel(IMUSensorModel):
    """Magnetometer sensor model with typical error characteristics."""

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize magnetometer model.

        Typical specifications for MEMS magnetometer:
        - Noise: 0.1 μT
        - Bias: 5 μT
        - Scale factor error: 200 ppm
        """
        config = {
            'noise_sigma': 0.1,  # μT
            'bias_instability': 0.01,  # μT
            'bias_correlation_time': 300.0,  # Slower drift
            'scale_error_ppm': 200.0,
            'misalignment_deg': 1.0,
            'initial_bias': np.random.randn(3) * 0.5,
            'seed': seed,
            'enable_bias': True,
            'enable_scale': True,
            'enable_misalignment': True
        }
        super().__init__(config)
