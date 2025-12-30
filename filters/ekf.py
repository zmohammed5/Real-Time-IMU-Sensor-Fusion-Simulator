"""
Extended Kalman Filter for Attitude Estimation

State vector: x = [q0, q1, q2, q3, bx, by, bz]^T
  - q: quaternion [w, x, y, z]
  - b: gyro bias (rad/s)

Process model:
  q̇ = 0.5 * Ω(ω - b) * q
  ḃ = 0  (bias modeled as random walk)

Measurement model (accelerometer):
  z_acc = R(q)^T * g + n_acc
  where g = [0, 0, -9.81]^T is gravity in world frame

Measurement model (magnetometer):
  z_mag = R(q)^T * m + n_mag
  where m is magnetic field in world frame

The EKF linearizes the nonlinear dynamics around the current state estimate.
"""

import numpy as np
from typing import Optional, Tuple
from sim.quaternion import (
    Quaternion, quaternion_normalize, quaternion_derivative,
    skew_symmetric
)


class ExtendedKalmanFilter:
    """Extended Kalman Filter for IMU-based attitude estimation."""

    def __init__(self,
                 initial_orientation: Optional[Quaternion] = None,
                 initial_bias: Optional[np.ndarray] = None,
                 process_noise: Optional[dict] = None,
                 measurement_noise: Optional[dict] = None,
                 gravity: np.ndarray = np.array([0, 0, -9.81]),
                 magnetic_field: np.ndarray = np.array([21.0, 0.0, -48.0])):
        """
        Initialize EKF.

        Args:
            initial_orientation: Initial orientation quaternion
            initial_bias: Initial gyro bias estimate (rad/s)
            process_noise: Process noise parameters
            measurement_noise: Measurement noise parameters
            gravity: Gravity vector in world frame (m/s²)
            magnetic_field: Magnetic field in world frame (μT)
        """
        # State: [quaternion(4), gyro_bias(3)]
        self.q = initial_orientation.q if initial_orientation else np.array([1, 0, 0, 0])
        self.bias = initial_bias if initial_bias is not None else np.zeros(3)

        # Ensure quaternion is normalized
        self.q = quaternion_normalize(self.q)

        # State covariance matrix (7x7)
        self.P = np.eye(7) * 0.1
        self.P[0:4, 0:4] *= 0.01  # Low initial uncertainty in orientation
        self.P[4:7, 4:7] *= 0.1   # Higher uncertainty in bias

        # Process noise covariance
        if process_noise is None:
            process_noise = {
                'gyro': 1e-4,      # Gyroscope noise (rad/s)²
                'bias': 1e-6       # Bias drift (rad/s)²
            }
        self.Q = np.zeros((7, 7))
        self.Q[0:4, 0:4] = np.eye(4) * process_noise['gyro']
        self.Q[4:7, 4:7] = np.eye(3) * process_noise['bias']

        # Measurement noise covariance
        if measurement_noise is None:
            measurement_noise = {
                'accel': 0.1,      # Accelerometer (m/s²)²
                'mag': 1.0         # Magnetometer (μT)²
            }
        self.R_accel = np.eye(3) * measurement_noise['accel']
        self.R_mag = np.eye(3) * measurement_noise['mag']

        # Reference vectors
        self.gravity = np.array(gravity, dtype=np.float64)
        self.mag_field = np.array(magnetic_field, dtype=np.float64)

        # Normalize reference vectors
        self.gravity_norm = self.gravity / np.linalg.norm(self.gravity)
        self.mag_field_norm = self.mag_field / np.linalg.norm(self.mag_field)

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

    def predict(self, gyro: np.ndarray, dt: float):
        """
        Prediction step using gyroscope measurements.

        Args:
            gyro: Gyroscope measurement (rad/s)
            dt: Time step (s)
        """
        # Corrected angular velocity
        omega = gyro - self.bias

        # --- State prediction ---
        # Quaternion dynamics: q̇ = 0.5 * Ω(ω) * q
        q_dot = quaternion_derivative(self.q, omega)
        self.q = self.q + q_dot * dt
        self.q = quaternion_normalize(self.q)

        # Bias dynamics: ḃ = 0 (constant)
        # self.bias remains unchanged

        # --- Covariance prediction ---
        # Linearize dynamics: F = ∂f/∂x
        F = self._compute_state_transition_matrix(omega, dt)

        # P_k = F * P_k-1 * F^T + Q
        self.P = F @ self.P @ F.T + self.Q * dt

        # Ensure symmetry
        self.P = 0.5 * (self.P + self.P.T)

    def update_accel(self, accel: np.ndarray):
        """
        Update step using accelerometer measurement.

        Args:
            accel: Accelerometer measurement (m/s²)
        """
        # Normalize accelerometer
        accel_norm = np.linalg.norm(accel)
        if accel_norm < 1e-6:
            return  # Skip update if invalid measurement

        z = accel / accel_norm

        # Predicted measurement: h(x) = R(q)^T * g_norm
        h = self._predict_accel_measurement()

        # Innovation: y = z - h(x)
        innovation = z - h

        # Measurement Jacobian: H = ∂h/∂x
        H = self._compute_accel_jacobian()

        # Innovation covariance: S = H * P * H^T + R
        S = H @ self.P @ H.T + self.R_accel

        # Kalman gain: K = P * H^T * S^-1
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return  # Skip update if S is singular

        # State update: x = x + K * y
        delta_x = K @ innovation

        # Update quaternion
        delta_q = delta_x[0:4]
        self.q = self.q + delta_q
        self.q = quaternion_normalize(self.q)

        # Update bias
        delta_bias = delta_x[4:7]
        self.bias = self.bias + delta_bias

        # Covariance update: P = (I - K*H) * P
        I_KH = np.eye(7) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_accel @ K.T

        # Ensure symmetry
        self.P = 0.5 * (self.P + self.P.T)

        # Store innovation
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
            return  # Skip update if invalid measurement

        z = mag / mag_norm

        # Predicted measurement: h(x) = R(q)^T * m_norm
        h = self._predict_mag_measurement()

        # Innovation: y = z - h(x)
        innovation = z - h

        # Measurement Jacobian: H = ∂h/∂x
        H = self._compute_mag_jacobian()

        # Innovation covariance: S = H * P * H^T + R
        S = H @ self.P @ H.T + self.R_mag

        # Kalman gain: K = P * H^T * S^-1
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return  # Skip update if S is singular

        # State update: x = x + K * y
        delta_x = K @ innovation

        # Update quaternion
        delta_q = delta_x[0:4]
        self.q = self.q + delta_q
        self.q = quaternion_normalize(self.q)

        # Update bias
        delta_bias = delta_x[4:7]
        self.bias = self.bias + delta_bias

        # Covariance update: P = (I - K*H) * P
        I_KH = np.eye(7) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_mag @ K.T

        # Ensure symmetry
        self.P = 0.5 * (self.P + self.P.T)

        return innovation

    def update(self,
               gyro: np.ndarray,
               accel: np.ndarray,
               mag: Optional[np.ndarray] = None,
               dt: float = 0.01) -> Quaternion:
        """
        Complete EKF update cycle.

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
        orientation = Quaternion.from_array(self.q)
        self.history['time'].append(self.time)
        self.history['orientation'].append(self.q.copy())
        self.history['bias'].append(self.bias.copy())
        self.history['euler'].append(orientation.to_euler())
        self.history['P_trace'].append(np.trace(self.P))
        self.history['innovation'].append({
            'accel': innov_accel if innov_accel is not None else np.zeros(3),
            'mag': innov_mag if innov_mag is not None else np.zeros(3)
        })

        return orientation

    def _compute_state_transition_matrix(self, omega: np.ndarray, dt: float) -> np.ndarray:
        """
        Compute state transition matrix F = I + ∂f/∂x * dt.

        This is the Jacobian of the state dynamics.

        Args:
            omega: Angular velocity (rad/s)
            dt: Time step (s)

        Returns:
            7x7 state transition matrix
        """
        F = np.eye(7)

        # Jacobian of quaternion dynamics w.r.t. quaternion
        # ∂q̇/∂q = 0.5 * Ω(ω)
        wx, wy, wz = omega
        Omega = 0.5 * np.array([
            [0, -wx, -wy, -wz],
            [wx, 0, wz, -wy],
            [wy, -wz, 0, wx],
            [wz, wy, -wx, 0]
        ])

        F[0:4, 0:4] += Omega * dt

        # Jacobian of quaternion dynamics w.r.t. bias
        # ∂q̇/∂b = -0.5 * ∂Ω/∂ω * q = -0.5 * Xi(q)
        # where Xi is related to quaternion multiplication
        qw, qx, qy, qz = self.q
        Xi = 0.5 * np.array([
            [-qx, -qy, -qz],
            [qw, -qz, qy],
            [qz, qw, -qx],
            [-qy, qx, qw]
        ])

        F[0:4, 4:7] = -Xi * dt

        # Bias dynamics: ḃ = 0, so ∂ḃ/∂b = 0
        # F[4:7, 4:7] is already identity

        return F

    def _predict_accel_measurement(self) -> np.ndarray:
        """
        Predict accelerometer measurement.

        h(x) = R(q)^T * g_norm

        Returns:
            Predicted normalized accelerometer reading
        """
        q_obj = Quaternion.from_array(self.q)
        R = q_obj.to_rotation_matrix()
        return R.T @ self.gravity_norm

    def _predict_mag_measurement(self) -> np.ndarray:
        """
        Predict magnetometer measurement.

        h(x) = R(q)^T * m_norm

        Returns:
            Predicted normalized magnetometer reading
        """
        q_obj = Quaternion.from_array(self.q)
        R = q_obj.to_rotation_matrix()
        return R.T @ self.mag_field_norm

    def _compute_accel_jacobian(self) -> np.ndarray:
        """
        Compute measurement Jacobian for accelerometer.

        H = ∂h/∂x where h(x) = R(q)^T * g

        Returns:
            3x7 Jacobian matrix
        """
        H = np.zeros((3, 7))

        # ∂h/∂q: derivative of R(q)^T * g w.r.t. quaternion
        # This is complex, use numerical or analytical form

        # Analytical form: ∂(R^T * v)/∂q for vector v
        qw, qx, qy, qz = self.q
        gx, gy, gz = self.gravity_norm

        # Jacobian (derived from rotation matrix differentiation)
        H[0, 0] = 2 * (qw * gx - qz * gy + qy * gz)
        H[0, 1] = 2 * (qx * gx + qy * gy + qz * gz)
        H[0, 2] = 2 * (-qy * gx + qx * gy + qw * gz)
        H[0, 3] = 2 * (-qz * gx - qw * gy + qx * gz)

        H[1, 0] = 2 * (qz * gx + qw * gy - qx * gz)
        H[1, 1] = 2 * (qy * gx - qx * gy - qw * gz)
        H[1, 2] = 2 * (qx * gx + qy * gy + qz * gz)
        H[1, 3] = 2 * (qw * gx - qz * gy + qy * gz)

        H[2, 0] = 2 * (-qy * gx + qx * gy + qw * gz)
        H[2, 1] = 2 * (qz * gx + qw * gy - qx * gz)
        H[2, 2] = 2 * (-qw * gx + qz * gy - qy * gz)
        H[2, 3] = 2 * (qx * gx + qy * gy + qz * gz)

        # ∂h/∂b = 0 (measurement doesn't depend on bias)
        # H[:, 4:7] is already zero

        return H

    def _compute_mag_jacobian(self) -> np.ndarray:
        """
        Compute measurement Jacobian for magnetometer.

        H = ∂h/∂x where h(x) = R(q)^T * m

        Returns:
            3x7 Jacobian matrix
        """
        H = np.zeros((3, 7))

        # Similar to accelerometer Jacobian
        qw, qx, qy, qz = self.q
        mx, my, mz = self.mag_field_norm

        H[0, 0] = 2 * (qw * mx - qz * my + qy * mz)
        H[0, 1] = 2 * (qx * mx + qy * my + qz * mz)
        H[0, 2] = 2 * (-qy * mx + qx * my + qw * mz)
        H[0, 3] = 2 * (-qz * mx - qw * my + qx * mz)

        H[1, 0] = 2 * (qz * mx + qw * my - qx * mz)
        H[1, 1] = 2 * (qy * mx - qx * my - qw * mz)
        H[1, 2] = 2 * (qx * mx + qy * my + qz * mz)
        H[1, 3] = 2 * (qw * mx - qz * my + qy * mz)

        H[2, 0] = 2 * (-qy * mx + qx * my + qw * mz)
        H[2, 1] = 2 * (qz * mx + qw * my - qx * mz)
        H[2, 2] = 2 * (-qw * mx + qz * my - qy * mz)
        H[2, 3] = 2 * (qx * mx + qy * my + qz * mz)

        return H

    def get_orientation(self) -> Quaternion:
        """Get current orientation estimate."""
        return Quaternion.from_array(self.q)

    def get_bias(self) -> np.ndarray:
        """Get current bias estimate."""
        return self.bias.copy()

    def get_covariance(self) -> np.ndarray:
        """Get current state covariance matrix."""
        return self.P.copy()

    def get_euler(self) -> Tuple[float, float, float]:
        """Get current orientation as Euler angles."""
        return Quaternion.from_array(self.q).to_euler()

    def reset(self, orientation: Optional[Quaternion] = None, bias: Optional[np.ndarray] = None):
        """Reset filter to initial state."""
        self.q = orientation.q if orientation else np.array([1, 0, 0, 0])
        self.bias = bias if bias is not None else np.zeros(3)
        self.q = quaternion_normalize(self.q)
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
