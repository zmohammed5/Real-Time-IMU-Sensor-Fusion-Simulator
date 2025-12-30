"""
Complementary Filter for Attitude Estimation

The complementary filter fuses gyroscope and accelerometer/magnetometer data
using a simple weighted combination:

    attitude = α * (attitude + gyro * dt) + (1-α) * (accel_mag_attitude)

where:
- α is the trust factor (typically 0.95-0.99)
- High α trusts gyroscope (good short-term, drifts long-term)
- Low α trusts accelerometer/magnetometer (noisy short-term, stable long-term)

This implementation uses quaternions for attitude representation.
"""

import numpy as np
from typing import Optional, Tuple
from sim.quaternion import (
    Quaternion, quaternion_integrate, quaternion_normalize,
    quaternion_slerp
)


class ComplementaryFilter:
    """Complementary filter for attitude estimation using IMU data."""

    def __init__(self,
                 alpha: float = 0.98,
                 initial_orientation: Optional[Quaternion] = None,
                 use_magnetometer: bool = True):
        """
        Initialize complementary filter.

        Args:
            alpha: Trust factor for gyroscope (0 to 1)
                  α close to 1: trust gyro more (responsive, may drift)
                  α close to 0: trust accel/mag more (stable, may be noisy)
            initial_orientation: Initial orientation quaternion
            use_magnetometer: Whether to use magnetometer for yaw correction
        """
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        self.alpha = alpha
        self.use_mag = use_magnetometer

        # State: orientation quaternion
        self.orientation = initial_orientation if initial_orientation else Quaternion()
        self.orientation.normalize()

        # Filter history
        self.history = {
            'time': [],
            'orientation': [],
            'euler': []
        }

        self.time = 0.0

    def update(self,
               gyro: np.ndarray,
               accel: np.ndarray,
               mag: Optional[np.ndarray] = None,
               dt: float = 0.01) -> Quaternion:
        """
        Update filter with new IMU measurements.

        Args:
            gyro: Gyroscope measurement (rad/s) in body frame
            accel: Accelerometer measurement (m/s²) in body frame
            mag: Magnetometer measurement (μT) in body frame (optional)
            dt: Time step (s)

        Returns:
            Updated orientation quaternion
        """
        # Step 1: Predict orientation using gyroscope (high-pass)
        q_gyro = self._gyro_predict(gyro, dt)

        # Step 2: Correct orientation using accelerometer (and magnetometer)
        q_accel_mag = self._accel_mag_correct(accel, mag)

        # Step 3: Fuse using complementary filter
        # Use SLERP for smooth interpolation
        # α * q_gyro + (1-α) * q_accel_mag
        self.orientation = Quaternion.from_array(
            quaternion_slerp(q_gyro.q, q_accel_mag.q, 1.0 - self.alpha)
        )

        self.orientation.normalize()

        # Update time
        self.time += dt

        # Store history
        self.history['time'].append(self.time)
        self.history['orientation'].append(self.orientation.q.copy())
        self.history['euler'].append(self.orientation.to_euler())

        return self.orientation

    def _gyro_predict(self, gyro: np.ndarray, dt: float) -> Quaternion:
        """
        Predict orientation using gyroscope integration.

        Args:
            gyro: Angular velocity (rad/s)
            dt: Time step (s)

        Returns:
            Predicted orientation
        """
        # Integrate: q_new = q + 0.5 * Ω(ω) * q * dt
        q_new = quaternion_integrate(self.orientation.q, gyro, dt)
        return Quaternion.from_array(q_new)

    def _accel_mag_correct(self,
                           accel: np.ndarray,
                           mag: Optional[np.ndarray] = None) -> Quaternion:
        """
        Compute orientation from accelerometer and magnetometer.

        This uses the TRIAD algorithm or tilt-compensated compass.

        Args:
            accel: Accelerometer measurement (m/s²)
            mag: Magnetometer measurement (μT)

        Returns:
            Orientation quaternion
        """
        # Normalize accelerometer
        accel_norm = np.linalg.norm(accel)
        if accel_norm < 1e-6:
            # No valid acceleration, return current orientation
            return self.orientation

        a = accel / accel_norm

        if self.use_mag and mag is not None:
            # Use TRIAD algorithm with accel and mag
            return self._triad_orientation(a, mag)
        else:
            # Use only accelerometer for tilt estimation
            return self._accel_only_orientation(a)

    def _accel_only_orientation(self, accel_normalized: np.ndarray) -> Quaternion:
        """
        Compute orientation from accelerometer only.

        This assumes accelerometer measures gravity (no linear acceleration).
        Roll and pitch can be determined, but yaw is unobservable.

        Args:
            accel_normalized: Normalized accelerometer vector

        Returns:
            Orientation quaternion (yaw = 0)
        """
        # Accelerometer should measure -gravity in body frame when stationary
        # a_body = R^T * [0, 0, -g]
        # So gravity direction in body frame is -a_body

        ax, ay, az = accel_normalized

        # Roll: rotation around x-axis
        roll = np.arctan2(ay, az)

        # Pitch: rotation around y-axis
        pitch = np.arctan2(-ax, np.sqrt(ay**2 + az**2))

        # Yaw: cannot be determined from accelerometer alone
        # Keep current yaw or set to 0
        yaw = 0.0

        return Quaternion.from_euler(roll, pitch, yaw)

    def _triad_orientation(self,
                          accel_normalized: np.ndarray,
                          mag: np.ndarray) -> Quaternion:
        """
        Compute orientation using TRIAD algorithm.

        TRIAD uses two vector observations to compute attitude.

        Args:
            accel_normalized: Normalized accelerometer (down direction)
            mag: Magnetometer measurement (north direction)

        Returns:
            Orientation quaternion
        """
        # Normalize magnetometer
        mag_norm = np.linalg.norm(mag)
        if mag_norm < 1e-6:
            # Invalid magnetometer, fall back to accel only
            return self._accel_only_orientation(accel_normalized)

        m = mag / mag_norm

        # Reference vectors in world frame
        # Gravity points down: [0, 0, -1] (after normalization)
        # Magnetic field: need to account for inclination
        # For simplicity, assume horizontal component points north
        # True magnetic field has both horizontal and vertical components

        # Build orthonormal reference frame in body frame
        # Down direction (from accelerometer)
        down = accel_normalized

        # East direction (perpendicular to down and mag)
        east = np.cross(down, m)
        east_norm = np.linalg.norm(east)
        if east_norm < 1e-6:
            # Magnetometer parallel to gravity, fall back to accel only
            return self._accel_only_orientation(accel_normalized)
        east = east / east_norm

        # North direction (perpendicular to down and east)
        north = np.cross(east, down)

        # Build rotation matrix from body to world
        # Columns are the basis vectors in world frame
        # R = [north, east, down] (NED frame)
        # But we need to be careful about frame conventions

        # Standard approach: build DCM (Direction Cosine Matrix)
        # Body frame axes expressed in world frame
        # For NED world frame:
        #   x_body points forward (north when aligned)
        #   y_body points right (east when aligned)
        #   z_body points down

        # Our measurements give us:
        #   down (z-axis direction)
        #   north (x-axis direction projected on horizontal)

        # Build rotation matrix: R_world_from_body
        # Columns are body frame axes in world coordinates
        R_body_from_world = np.column_stack([north, east, down])

        # We want world to body, so transpose
        # Actually, let's use the proper convention
        # R transforms from body to world: v_world = R * v_body

        R = R_body_from_world.T

        return Quaternion.from_rotation_matrix(R)

    def get_orientation(self) -> Quaternion:
        """Get current orientation estimate."""
        return self.orientation

    def get_euler(self) -> Tuple[float, float, float]:
        """Get current orientation as Euler angles (roll, pitch, yaw)."""
        return self.orientation.to_euler()

    def get_orientation_quaternion(self) -> np.ndarray:
        """Get current orientation as quaternion array [w, x, y, z]."""
        return self.orientation.q

    def reset(self, orientation: Optional[Quaternion] = None):
        """
        Reset filter to initial state.

        Args:
            orientation: New orientation (or identity if None)
        """
        self.orientation = orientation if orientation else Quaternion()
        self.orientation.normalize()
        self.time = 0.0
        self.history = {'time': [], 'orientation': [], 'euler': []}

    def get_history(self) -> dict:
        """Get filter history."""
        return {
            'time': np.array(self.history['time']),
            'orientation': np.array(self.history['orientation']),
            'euler': np.array(self.history['euler'])
        }

    def set_alpha(self, alpha: float):
        """
        Set new alpha value.

        Args:
            alpha: New trust factor (0 to 1)
        """
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha

    def get_alpha(self) -> float:
        """Get current alpha value."""
        return self.alpha
