"""
Tests for Quaternion Mathematics

Verifies:
- Quaternion normalization
- Multiplication
- Rotation operations
- Conversions (Euler, axis-angle, rotation matrix)
- Mathematical properties
"""

import unittest
import numpy as np
from sim.quaternion import (
    Quaternion,
    quaternion_multiply,
    quaternion_normalize,
    quaternion_conjugate,
    quaternion_derivative,
    quaternion_integrate,
    skew_symmetric
)


class TestQuaternion(unittest.TestCase):
    """Test quaternion operations."""

    def setUp(self):
        """Set up test fixtures."""
        self.q_identity = Quaternion(1, 0, 0, 0)
        self.q_90_z = Quaternion.from_euler(0, 0, np.pi/2)

    def test_normalization(self):
        """Test quaternion normalization."""
        q = Quaternion(2, 0, 0, 0)
        q.normalize()
        norm = np.linalg.norm(q.q)
        self.assertAlmostEqual(norm, 1.0, places=10)

    def test_identity_multiplication(self):
        """Test multiplication with identity quaternion."""
        q = Quaternion.from_euler(0.1, 0.2, 0.3)
        result = self.q_identity * q

        np.testing.assert_array_almost_equal(result.q, q.q)

    def test_conjugate(self):
        """Test quaternion conjugate."""
        q = Quaternion(1, 2, 3, 4)
        q_conj = q.conjugate()

        self.assertEqual(q_conj.q[0], q.q[0])
        self.assertEqual(q_conj.q[1], -q.q[1])
        self.assertEqual(q_conj.q[2], -q.q[2])
        self.assertEqual(q_conj.q[3], -q.q[3])

    def test_inverse(self):
        """Test quaternion inverse."""
        q = Quaternion.from_euler(0.1, 0.2, 0.3)
        q_inv = q.inverse()
        result = q * q_inv

        # Should be identity
        np.testing.assert_array_almost_equal(result.q, self.q_identity.q, decimal=10)

    def test_rotation_x_axis(self):
        """Test rotation of x-axis vector."""
        # 90 degree rotation around z-axis
        v = np.array([1, 0, 0])
        v_rotated = self.q_90_z.rotate_vector(v)

        # Should point in +y direction
        expected = np.array([0, 1, 0])
        np.testing.assert_array_almost_equal(v_rotated, expected, decimal=10)

    def test_rotation_matrix_consistency(self):
        """Test that rotation matrix gives same result as quaternion rotation."""
        q = Quaternion.from_euler(0.1, 0.2, 0.3)
        R = q.to_rotation_matrix()

        v = np.array([1, 2, 3])
        v_rotated_q = q.rotate_vector(v)
        v_rotated_R = R @ v

        np.testing.assert_array_almost_equal(v_rotated_q, v_rotated_R, decimal=10)

    def test_euler_conversion_roundtrip(self):
        """Test Euler angle conversion round-trip."""
        roll, pitch, yaw = 0.1, 0.2, 0.3

        q = Quaternion.from_euler(roll, pitch, yaw)
        roll_out, pitch_out, yaw_out = q.to_euler()

        self.assertAlmostEqual(roll, roll_out, places=10)
        self.assertAlmostEqual(pitch, pitch_out, places=10)
        self.assertAlmostEqual(yaw, yaw_out, places=10)

    def test_axis_angle_conversion_roundtrip(self):
        """Test axis-angle conversion round-trip."""
        axis = np.array([0, 0, 1])
        angle = np.pi / 4

        q = Quaternion.from_axis_angle(axis, angle)
        axis_out, angle_out = q.to_axis_angle()

        np.testing.assert_array_almost_equal(axis, axis_out, decimal=10)
        self.assertAlmostEqual(angle, angle_out, places=10)

    def test_rotation_matrix_conversion_roundtrip(self):
        """Test rotation matrix conversion round-trip."""
        q_in = Quaternion.from_euler(0.1, 0.2, 0.3)
        R = q_in.to_rotation_matrix()
        q_out = Quaternion.from_rotation_matrix(R)

        # Quaternions may differ by sign (double cover)
        # Check if they represent same rotation
        dot_product = np.dot(q_in.q, q_out.q)
        self.assertAlmostEqual(abs(dot_product), 1.0, places=10)

    def test_quaternion_derivative(self):
        """Test quaternion derivative computation."""
        q = np.array([1, 0, 0, 0])
        omega = np.array([1, 0, 0])  # Rotating around x-axis

        q_dot = quaternion_derivative(q, omega)

        # Expected: dq/dt = 0.5 * Ω(ω) * q
        expected = 0.5 * np.array([0, 1, 0, 0])
        np.testing.assert_array_almost_equal(q_dot, expected, decimal=10)

    def test_quaternion_integration(self):
        """Test quaternion integration."""
        q = np.array([1, 0, 0, 0])
        omega = np.array([0, 0, 1])  # Rotating around z-axis
        dt = 0.01

        q_new = quaternion_integrate(q, omega, dt)

        # Should still be normalized
        norm = np.linalg.norm(q_new)
        self.assertAlmostEqual(norm, 1.0, places=10)

    def test_skew_symmetric_matrix(self):
        """Test skew-symmetric matrix creation."""
        v = np.array([1, 2, 3])
        S = skew_symmetric(v)

        # Should be skew-symmetric: S = -S^T
        np.testing.assert_array_almost_equal(S, -S.T)

        # Test cross product property: S @ w = v × w
        w = np.array([4, 5, 6])
        cross_product_direct = np.cross(v, w)
        cross_product_matrix = S @ w

        np.testing.assert_array_almost_equal(cross_product_direct, cross_product_matrix)

    def test_quaternion_multiplication_associative(self):
        """Test associativity of quaternion multiplication."""
        q1 = Quaternion.from_euler(0.1, 0, 0)
        q2 = Quaternion.from_euler(0, 0.2, 0)
        q3 = Quaternion.from_euler(0, 0, 0.3)

        # (q1 * q2) * q3 should equal q1 * (q2 * q3)
        result1 = (q1 * q2) * q3
        result2 = q1 * (q2 * q3)

        np.testing.assert_array_almost_equal(result1.q, result2.q, decimal=10)


if __name__ == '__main__':
    unittest.main()
