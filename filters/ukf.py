"""
Unscented Kalman Filter for Attitude Estimation

The UKF uses the Unscented Transform to handle nonlinear systems without
computing Jacobians. It propagates a set of sigma points through the
nonlinear functions.

State vector: x = [q0, q1, q2, q3, bx, by, bz]^T
  - q: quaternion [w, x, y, z]
  - b: gyro bias (rad/s)

Key advantages over EKF:
- No Jacobian computation required
- Better handling of severe nonlinearities
- More accurate covariance propagation

Sigma Point Generation:
For state x with covariance P:
  χ_0 = x
  χ_i = x + (√((n+λ)P))_i    for i = 1,...,n
  χ_i = x - (√((n+λ)P))_i    for i = n+1,...,2n

where n is state dimension and λ is scaling parameter.
"""

import numpy as np
from typing import Optional, Tuple
from sim.quaternion import (
    Quaternion, quaternion_normalize, quaternion_derivative,
    quaternion_multiply
)


class UnscentedKalmanFilter:
    """Unscented Kalman Filter for IMU-based attitude estimation."""

    def __init__(self,
                 initial_orientation: Optional[Quaternion] = None,
                 initial_bias: Optional[np.ndarray] = None,
                 process_noise: Optional[dict] = None,
                 measurement_noise: Optional[dict] = None,
                 gravity: np.ndarray = np.array([0, 0, -9.81]),
                 magnetic_field: np.ndarray = np.array([21.0, 0.0, -48.0]),
                 alpha: float = 0.001,
                 beta: float = 2.0,
                 kappa: float = 0.0):
        """
        Initialize UKF.

        Args:
            initial_orientation: Initial orientation quaternion
            initial_bias: Initial gyro bias estimate (rad/s)
            process_noise: Process noise parameters
            measurement_noise: Measurement noise parameters
            gravity: Gravity vector in world frame (m/s²)
            magnetic_field: Magnetic field in world frame (μT)
            alpha: Sigma point spread parameter (typically 1e-3)
            beta: Prior knowledge parameter (2 for Gaussian)
            kappa: Secondary scaling parameter (typically 0 or 3-n)
        """
        # State: [quaternion(4), gyro_bias(3)]
        self.n = 7  # State dimension

        self.x = np.zeros(7)
        self.x[0:4] = initial_orientation.q if initial_orientation else np.array([1, 0, 0, 0])
        self.x[4:7] = initial_bias if initial_bias is not None else np.zeros(3)

        # Ensure quaternion is normalized
        self.x[0:4] = quaternion_normalize(self.x[0:4])

        # State covariance matrix
        self.P = np.eye(7) * 0.1
        self.P[0:4, 0:4] *= 0.01
        self.P[4:7, 4:7] *= 0.1

        # Process noise covariance
        if process_noise is None:
            process_noise = {
                'gyro': 1e-4,
                'bias': 1e-6
            }
        self.Q = np.zeros((7, 7))
        self.Q[0:4, 0:4] = np.eye(4) * process_noise['gyro']
        self.Q[4:7, 4:7] = np.eye(3) * process_noise['bias']

        # Measurement noise covariance
        if measurement_noise is None:
            measurement_noise = {
                'accel': 0.1,
                'mag': 1.0
            }
        self.R_accel = np.eye(3) * measurement_noise['accel']
        self.R_mag = np.eye(3) * measurement_noise['mag']

        # Reference vectors
        self.gravity = np.array(gravity, dtype=np.float64)
        self.mag_field = np.array(magnetic_field, dtype=np.float64)
        self.gravity_norm = self.gravity / np.linalg.norm(self.gravity)
        self.mag_field_norm = self.mag_field / np.linalg.norm(self.mag_field)

        # UKF parameters
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa

        # Compute lambda
        self.lambda_ = alpha**2 * (self.n + kappa) - self.n

        # Compute weights
        self._compute_weights()

        # History
        self.history = {
            'time': [],
            'orientation': [],
            'bias': [],
            'euler': [],
            'P_trace': [],
            'innovation': []
        }

        self.time = 0.0

    def _compute_weights(self):
        """Compute sigma point weights."""
        n = self.n
        lambda_ = self.lambda_

        # Weights for mean
        self.W_m = np.zeros(2 * n + 1)
        self.W_m[0] = lambda_ / (n + lambda_)
        self.W_m[1:] = 1.0 / (2 * (n + lambda_))

        # Weights for covariance
        self.W_c = np.zeros(2 * n + 1)
        self.W_c[0] = lambda_ / (n + lambda_) + (1 - self.alpha**2 + self.beta)
        self.W_c[1:] = 1.0 / (2 * (n + lambda_))

    def _generate_sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        """
        Generate sigma points.

        Args:
            x: State vector (n,)
            P: Covariance matrix (n, n)

        Returns:
            Sigma points (2n+1, n)
        """
        n = self.n
        lambda_ = self.lambda_

        # Number of sigma points
        num_sigma = 2 * n + 1

        # Initialize sigma points
        sigma_points = np.zeros((num_sigma, n))

        # Mean sigma point
        sigma_points[0] = x

        # Compute matrix square root: sqrt((n + lambda) * P)
        try:
            # Cholesky decomposition (more efficient)
            L = np.linalg.cholesky((n + lambda_) * P)
        except np.linalg.LinAlgError:
            # Fall back to SVD if Cholesky fails
            U, S, Vt = np.linalg.svd(P)
            L = U @ np.diag(np.sqrt(S * (n + lambda_)))

        # Generate remaining sigma points
        for i in range(n):
            sigma_points[i + 1] = x + L[:, i]
            sigma_points[n + i + 1] = x - L[:, i]

        # Normalize quaternion part of each sigma point
        for i in range(num_sigma):
            sigma_points[i, 0:4] = quaternion_normalize(sigma_points[i, 0:4])

        return sigma_points

    def _propagate_sigma_point(self, sigma: np.ndarray, gyro: np.ndarray, dt: float) -> np.ndarray:
        """
        Propagate a single sigma point through process model.

        Args:
            sigma: Sigma point [q, b]
            gyro: Gyroscope measurement
            dt: Time step

        Returns:
            Propagated sigma point
        """
        q = sigma[0:4]
        bias = sigma[4:7]

        # Corrected angular velocity
        omega = gyro - bias

        # Quaternion dynamics: q̇ = 0.5 * Ω(ω) * q
        q_dot = quaternion_derivative(q, omega)
        q_new = q + q_dot * dt
        q_new = quaternion_normalize(q_new)

        # Bias dynamics: ḃ = 0
        bias_new = bias

        return np.concatenate([q_new, bias_new])

    def _measurement_model_accel(self, x: np.ndarray) -> np.ndarray:
        """
        Accelerometer measurement model.

        Args:
            x: State vector

        Returns:
            Predicted measurement
        """
        q = x[0:4]
        q_obj = Quaternion.from_array(q)
        R = q_obj.to_rotation_matrix()
        return R.T @ self.gravity_norm

    def _measurement_model_mag(self, x: np.ndarray) -> np.ndarray:
        """
        Magnetometer measurement model.

        Args:
            x: State vector

        Returns:
            Predicted measurement
        """
        q = x[0:4]
        q_obj = Quaternion.from_array(q)
        R = q_obj.to_rotation_matrix()
        return R.T @ self.mag_field_norm

    def predict(self, gyro: np.ndarray, dt: float):
        """
        Prediction step using gyroscope measurements.

        Args:
            gyro: Gyroscope measurement (rad/s)
            dt: Time step (s)
        """
        # Generate sigma points
        sigma_points = self._generate_sigma_points(self.x, self.P)

        # Propagate sigma points through process model
        sigma_points_pred = np.zeros_like(sigma_points)
        for i in range(len(sigma_points)):
            sigma_points_pred[i] = self._propagate_sigma_point(sigma_points[i], gyro, dt)

        # Compute predicted mean
        x_pred = np.sum(self.W_m[:, np.newaxis] * sigma_points_pred, axis=0)
        x_pred[0:4] = quaternion_normalize(x_pred[0:4])

        # Compute predicted covariance
        P_pred = np.zeros((self.n, self.n))
        for i in range(len(sigma_points_pred)):
            dx = sigma_points_pred[i] - x_pred
            # Handle quaternion difference properly (minimal difference)
            dx[0:4] = self._quaternion_difference(sigma_points_pred[i, 0:4], x_pred[0:4])
            P_pred += self.W_c[i] * np.outer(dx, dx)

        P_pred += self.Q * dt

        # Update state and covariance
        self.x = x_pred
        self.P = P_pred

        # Ensure symmetry
        self.P = 0.5 * (self.P + self.P.T)

    def _quaternion_difference(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """
        Compute minimal difference between quaternions.

        This handles the double-cover property of quaternions.

        Args:
            q1, q2: Quaternions

        Returns:
            Difference vector (minimal representation)
        """
        # Ensure shortest path
        if np.dot(q1, q2) < 0:
            q1 = -q1

        # Simple difference (small angle approximation)
        dq = q1 - q2

        return dq

    def update_accel(self, accel: np.ndarray):
        """
        Update step using accelerometer measurement.

        Args:
            accel: Accelerometer measurement (m/s²)
        """
        # Normalize accelerometer
        accel_norm = np.linalg.norm(accel)
        if accel_norm < 1e-6:
            return

        z = accel / accel_norm

        # Generate sigma points
        sigma_points = self._generate_sigma_points(self.x, self.P)

        # Propagate sigma points through measurement model
        z_dim = 3
        Z_sigma = np.zeros((len(sigma_points), z_dim))
        for i in range(len(sigma_points)):
            Z_sigma[i] = self._measurement_model_accel(sigma_points[i])

        # Predicted measurement mean
        z_pred = np.sum(self.W_m[:, np.newaxis] * Z_sigma, axis=0)

        # Innovation covariance
        P_zz = np.zeros((z_dim, z_dim))
        for i in range(len(Z_sigma)):
            dz = Z_sigma[i] - z_pred
            P_zz += self.W_c[i] * np.outer(dz, dz)
        P_zz += self.R_accel

        # Cross-covariance
        P_xz = np.zeros((self.n, z_dim))
        for i in range(len(sigma_points)):
            dx = sigma_points[i] - self.x
            dx[0:4] = self._quaternion_difference(sigma_points[i, 0:4], self.x[0:4])
            dz = Z_sigma[i] - z_pred
            P_xz += self.W_c[i] * np.outer(dx, dz)

        # Kalman gain
        try:
            K = P_xz @ np.linalg.inv(P_zz)
        except np.linalg.LinAlgError:
            return

        # Innovation
        innovation = z - z_pred

        # State update
        self.x = self.x + K @ innovation
        self.x[0:4] = quaternion_normalize(self.x[0:4])

        # Covariance update
        self.P = self.P - K @ P_zz @ K.T

        # Ensure symmetry
        self.P = 0.5 * (self.P + self.P.T)

        return innovation

    def update_mag(self, mag: np.ndarray):
        """
        Update step using magnetometer measurement.

        Args:
            mag: Magnetometer measurement (μT)
        """
        # Normalize magnetometer
        mag_norm = np.linalg.norm(mag)
        if mag_norm < 1e-6:
            return

        z = mag / mag_norm

        # Generate sigma points
        sigma_points = self._generate_sigma_points(self.x, self.P)

        # Propagate sigma points through measurement model
        z_dim = 3
        Z_sigma = np.zeros((len(sigma_points), z_dim))
        for i in range(len(sigma_points)):
            Z_sigma[i] = self._measurement_model_mag(sigma_points[i])

        # Predicted measurement mean
        z_pred = np.sum(self.W_m[:, np.newaxis] * Z_sigma, axis=0)

        # Innovation covariance
        P_zz = np.zeros((z_dim, z_dim))
        for i in range(len(Z_sigma)):
            dz = Z_sigma[i] - z_pred
            P_zz += self.W_c[i] * np.outer(dz, dz)
        P_zz += self.R_mag

        # Cross-covariance
        P_xz = np.zeros((self.n, z_dim))
        for i in range(len(sigma_points)):
            dx = sigma_points[i] - self.x
            dx[0:4] = self._quaternion_difference(sigma_points[i, 0:4], self.x[0:4])
            dz = Z_sigma[i] - z_pred
            P_xz += self.W_c[i] * np.outer(dx, dz)

        # Kalman gain
        try:
            K = P_xz @ np.linalg.inv(P_zz)
        except np.linalg.LinAlgError:
            return

        # Innovation
        innovation = z - z_pred

        # State update
        self.x = self.x + K @ innovation
        self.x[0:4] = quaternion_normalize(self.x[0:4])

        # Covariance update
        self.P = self.P - K @ P_zz @ K.T

        # Ensure symmetry
        self.P = 0.5 * (self.P + self.P.T)

        return innovation

    def update(self,
               gyro: np.ndarray,
               accel: np.ndarray,
               mag: Optional[np.ndarray] = None,
               dt: float = 0.01) -> Quaternion:
        """
        Complete UKF update cycle.

        Args:
            gyro: Gyroscope measurement (rad/s)
            accel: Accelerometer measurement (m/s²)
            mag: Magnetometer measurement (μT)
            dt: Time step (s)

        Returns:
            Updated orientation quaternion
        """
        # Prediction
        self.predict(gyro, dt)

        # Update with accelerometer
        innov_accel = self.update_accel(accel)

        # Update with magnetometer
        innov_mag = None
        if mag is not None:
            innov_mag = self.update_mag(mag)

        # Update time
        self.time += dt

        # Store history
        orientation = Quaternion.from_array(self.x[0:4])
        self.history['time'].append(self.time)
        self.history['orientation'].append(self.x[0:4].copy())
        self.history['bias'].append(self.x[4:7].copy())
        self.history['euler'].append(orientation.to_euler())
        self.history['P_trace'].append(np.trace(self.P))
        self.history['innovation'].append({
            'accel': innov_accel if innov_accel is not None else np.zeros(3),
            'mag': innov_mag if innov_mag is not None else np.zeros(3)
        })

        return orientation

    def get_orientation(self) -> Quaternion:
        """Get current orientation estimate."""
        return Quaternion.from_array(self.x[0:4])

    def get_bias(self) -> np.ndarray:
        """Get current bias estimate."""
        return self.x[4:7].copy()

    def get_covariance(self) -> np.ndarray:
        """Get current state covariance matrix."""
        return self.P.copy()

    def get_euler(self) -> Tuple[float, float, float]:
        """Get current orientation as Euler angles."""
        return Quaternion.from_array(self.x[0:4]).to_euler()

    def reset(self, orientation: Optional[Quaternion] = None, bias: Optional[np.ndarray] = None):
        """Reset filter to initial state."""
        self.x[0:4] = orientation.q if orientation else np.array([1, 0, 0, 0])
        self.x[4:7] = bias if bias is not None else np.zeros(3)
        self.x[0:4] = quaternion_normalize(self.x[0:4])
        self.P = np.eye(7) * 0.1
        self.time = 0.0
        self.history = {
            'time': [], 'orientation': [], 'bias': [],
            'euler': [], 'P_trace': [], 'innovation': []
        }

    def get_history(self) -> dict:
        """Get filter history."""
        return {
            'time': np.array(self.history['time']),
            'orientation': np.array(self.history['orientation']),
            'bias': np.array(self.history['bias']),
            'euler': np.array(self.history['euler']),
            'P_trace': np.array(self.history['P_trace']),
            'innovation': self.history['innovation']
        }
