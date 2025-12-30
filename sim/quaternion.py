"""
Quaternion Mathematics Utilities

This module provides comprehensive quaternion operations for 3D rotations.
Quaternions are represented as [w, x, y, z] where w is the scalar part.

Mathematical Background:
- Unit quaternion q = w + xi + yj + zk represents rotation
- ||q|| = 1 for valid rotations
- q* = [w, -x, -y, -z] is the conjugate
- Composition: q2 ∘ q1 = q2 ⊗ q1 (quaternion multiplication)
"""

import numpy as np
from typing import Union, Tuple


class Quaternion:
    """Quaternion class for 3D rotation operations."""

    def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        """
        Initialize quaternion.

        Args:
            w: Scalar part
            x, y, z: Vector parts
        """
        self.q = np.array([w, x, y, z], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'Quaternion':
        """Create quaternion from numpy array [w, x, y, z]."""
        q = cls()
        q.q = np.array(arr, dtype=np.float64)
        return q

    @classmethod
    def from_axis_angle(cls, axis: np.ndarray, angle: float) -> 'Quaternion':
        """
        Create quaternion from axis-angle representation.

        Args:
            axis: 3D rotation axis (will be normalized)
            angle: Rotation angle in radians

        Returns:
            Quaternion representing the rotation
        """
        axis = np.array(axis, dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        half_angle = angle / 2.0
        w = np.cos(half_angle)
        xyz = axis * np.sin(half_angle)
        return cls(w, xyz[0], xyz[1], xyz[2])

    @classmethod
    def from_euler(cls, roll: float, pitch: float, yaw: float, seq: str = 'ZYX') -> 'Quaternion':
        """
        Create quaternion from Euler angles.

        Args:
            roll: Rotation around x-axis (radians)
            pitch: Rotation around y-axis (radians)
            yaw: Rotation around z-axis (radians)
            seq: Rotation sequence (default: 'ZYX')

        Returns:
            Quaternion representing the rotation
        """
        if seq == 'ZYX':
            # Aerospace sequence: yaw-pitch-roll
            cy = np.cos(yaw * 0.5)
            sy = np.sin(yaw * 0.5)
            cp = np.cos(pitch * 0.5)
            sp = np.sin(pitch * 0.5)
            cr = np.cos(roll * 0.5)
            sr = np.sin(roll * 0.5)

            w = cr * cp * cy + sr * sp * sy
            x = sr * cp * cy - cr * sp * sy
            y = cr * sp * cy + sr * cp * sy
            z = cr * cp * sy - sr * sp * cy

            return cls(w, x, y, z)
        else:
            raise NotImplementedError(f"Sequence {seq} not implemented")

    @classmethod
    def from_rotation_matrix(cls, R: np.ndarray) -> 'Quaternion':
        """
        Create quaternion from rotation matrix.

        Args:
            R: 3x3 rotation matrix

        Returns:
            Quaternion representing the rotation
        """
        trace = np.trace(R)

        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s

        return cls(w, x, y, z)

    def normalize(self) -> 'Quaternion':
        """Normalize quaternion to unit length."""
        norm = np.linalg.norm(self.q)
        if norm > 1e-10:
            self.q = self.q / norm
        return self

    def conjugate(self) -> 'Quaternion':
        """Return conjugate quaternion q* = [w, -x, -y, -z]."""
        return Quaternion.from_array([self.q[0], -self.q[1], -self.q[2], -self.q[3]])

    def inverse(self) -> 'Quaternion':
        """Return inverse quaternion (for unit quaternions, inverse = conjugate)."""
        norm_sq = np.dot(self.q, self.q)
        conj = self.conjugate()
        conj.q = conj.q / norm_sq
        return conj

    def __mul__(self, other: Union['Quaternion', np.ndarray]) -> Union['Quaternion', np.ndarray]:
        """
        Quaternion multiplication or vector rotation.

        Args:
            other: Another quaternion or 3D vector

        Returns:
            Product quaternion or rotated vector
        """
        if isinstance(other, Quaternion):
            # Quaternion multiplication: q1 ⊗ q2
            w1, x1, y1, z1 = self.q
            w2, x2, y2, z2 = other.q

            w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
            x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
            y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
            z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

            return Quaternion(w, x, y, z)
        elif isinstance(other, np.ndarray) and other.shape == (3,):
            # Rotate vector: v' = q ⊗ [0, v] ⊗ q*
            return self.rotate_vector(other)
        else:
            raise TypeError(f"Cannot multiply quaternion with {type(other)}")

    def rotate_vector(self, v: np.ndarray) -> np.ndarray:
        """
        Rotate a 3D vector using this quaternion.

        Args:
            v: 3D vector

        Returns:
            Rotated vector
        """
        # v' = q ⊗ [0, v] ⊗ q*
        # Optimized version without creating intermediate quaternions
        w, x, y, z = self.q
        vx, vy, vz = v

        # First: q ⊗ [0, v]
        t_w = -x * vx - y * vy - z * vz
        t_x = w * vx + y * vz - z * vy
        t_y = w * vy - x * vz + z * vx
        t_z = w * vz + x * vy - y * vx

        # Second: result ⊗ q*
        result_x = -t_w * x + t_x * w - t_y * z + t_z * y
        result_y = -t_w * y + t_x * z + t_y * w - t_z * x
        result_z = -t_w * z - t_x * y + t_y * x + t_z * w

        return np.array([result_x, result_y, result_z])

    def to_rotation_matrix(self) -> np.ndarray:
        """
        Convert quaternion to 3x3 rotation matrix.

        Returns:
            3x3 rotation matrix
        """
        w, x, y, z = self.q

        R = np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
        ])

        return R

    def to_euler(self, seq: str = 'ZYX') -> Tuple[float, float, float]:
        """
        Convert quaternion to Euler angles.

        Args:
            seq: Rotation sequence (default: 'ZYX')

        Returns:
            (roll, pitch, yaw) in radians
        """
        if seq == 'ZYX':
            w, x, y, z = self.q

            # Roll (x-axis rotation)
            sinr_cosp = 2 * (w * x + y * z)
            cosr_cosp = 1 - 2 * (x**2 + y**2)
            roll = np.arctan2(sinr_cosp, cosr_cosp)

            # Pitch (y-axis rotation)
            sinp = 2 * (w * y - z * x)
            if abs(sinp) >= 1:
                pitch = np.copysign(np.pi / 2, sinp)  # Use 90 degrees if out of range
            else:
                pitch = np.arcsin(sinp)

            # Yaw (z-axis rotation)
            siny_cosp = 2 * (w * z + x * y)
            cosy_cosp = 1 - 2 * (y**2 + z**2)
            yaw = np.arctan2(siny_cosp, cosy_cosp)

            return roll, pitch, yaw
        else:
            raise NotImplementedError(f"Sequence {seq} not implemented")

    def to_axis_angle(self) -> Tuple[np.ndarray, float]:
        """
        Convert quaternion to axis-angle representation.

        Returns:
            (axis, angle) where axis is 3D unit vector and angle in radians
        """
        w, x, y, z = self.q

        angle = 2 * np.arccos(np.clip(w, -1.0, 1.0))

        sin_half_angle = np.sqrt(1 - w**2)
        if sin_half_angle < 1e-10:
            # Small angle, return arbitrary axis
            axis = np.array([1.0, 0.0, 0.0])
        else:
            axis = np.array([x, y, z]) / sin_half_angle

        return axis, angle

    def __repr__(self) -> str:
        """String representation."""
        return f"Quaternion(w={self.q[0]:.4f}, x={self.q[1]:.4f}, y={self.q[2]:.4f}, z={self.q[3]:.4f})"

    def __array__(self) -> np.ndarray:
        """Allow numpy array conversion."""
        return self.q


def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Multiply two quaternions (vectorized version).

    Args:
        q1, q2: Quaternions as [w, x, y, z] arrays

    Returns:
        Product quaternion
    """
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return np.array([w, x, y, z])


def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
    """Return conjugate of quaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quaternion_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize quaternion to unit length."""
    norm = np.linalg.norm(q)
    if norm > 1e-10:
        return q / norm
    return q


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """
    Create skew-symmetric matrix from 3D vector.

    Used in quaternion kinematics: [v]× for cross product.

    Args:
        v: 3D vector

    Returns:
        3x3 skew-symmetric matrix
    """
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])


def quaternion_derivative(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """
    Compute quaternion time derivative.

    Kinematic equation: dq/dt = 0.5 * Ω(ω) * q
    where Ω(ω) is the quaternion rate matrix.

    Args:
        q: Current quaternion [w, x, y, z]
        omega: Angular velocity vector [wx, wy, wz] in body frame (rad/s)

    Returns:
        Quaternion derivative dq/dt
    """
    wx, wy, wz = omega

    # Quaternion rate matrix Ω(ω)
    Omega = np.array([
        [0, -wx, -wy, -wz],
        [wx, 0, wz, -wy],
        [wy, -wz, 0, wx],
        [wz, wy, -wx, 0]
    ])

    return 0.5 * Omega @ q


def quaternion_integrate(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
    """
    Integrate quaternion using angular velocity (first-order).

    Args:
        q: Current quaternion
        omega: Angular velocity (rad/s)
        dt: Time step (s)

    Returns:
        Updated quaternion
    """
    q_dot = quaternion_derivative(q, omega)
    q_new = q + q_dot * dt
    return quaternion_normalize(q_new)


def quaternion_slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    """
    Spherical linear interpolation between two quaternions.

    Args:
        q1, q2: Start and end quaternions
        t: Interpolation parameter [0, 1]

    Returns:
        Interpolated quaternion
    """
    # Ensure shortest path
    dot = np.dot(q1, q2)
    if dot < 0:
        q2 = -q2
        dot = -dot

    # Clamp dot product
    dot = np.clip(dot, -1.0, 1.0)

    # Compute angle
    theta = np.arccos(dot)

    if theta < 1e-6:
        # Quaternions very close, use linear interpolation
        return quaternion_normalize(q1 + t * (q2 - q1))

    # SLERP formula
    sin_theta = np.sin(theta)
    w1 = np.sin((1 - t) * theta) / sin_theta
    w2 = np.sin(t * theta) / sin_theta

    return w1 * q1 + w2 * q2
