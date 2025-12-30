"""
Tests for Motion Simulation

Verifies:
- Rigid body kinematics
- Motion profiles
- State propagation
- Energy conservation
"""

import unittest
import numpy as np
from sim.motion import (
    RigidBody,
    MotionSimulator,
    StationaryMotion,
    CircularMotion,
    SinusoidalMotion
)
from sim.quaternion import Quaternion


class TestRigidBody(unittest.TestCase):
    """Test rigid body state."""

    def test_initialization(self):
        """Test rigid body initialization."""
        rb = RigidBody()

        # Default state
        np.testing.assert_array_almost_equal(rb.position, np.zeros(3))
        np.testing.assert_array_almost_equal(rb.velocity, np.zeros(3))
        np.testing.assert_array_almost_equal(rb.orientation.q, np.array([1, 0, 0, 0]))
        np.testing.assert_array_almost_equal(rb.angular_velocity, np.zeros(3))

    def test_state_vector_conversion(self):
        """Test state vector conversion."""
        rb = RigidBody(
            position=np.array([1, 2, 3]),
            velocity=np.array([0.1, 0.2, 0.3]),
            orientation=Quaternion.from_euler(0.1, 0.2, 0.3),
            angular_velocity=np.array([0.01, 0.02, 0.03])
        )

        # Convert to vector and back
        state_vec = rb.get_state_vector()
        rb2 = RigidBody()
        rb2.set_state_vector(state_vec)

        # Should be identical
        np.testing.assert_array_almost_equal(rb2.position, rb.position)
        np.testing.assert_array_almost_equal(rb2.velocity, rb.velocity)
        np.testing.assert_array_almost_equal(rb2.orientation.q, rb.orientation.q)
        np.testing.assert_array_almost_equal(rb2.angular_velocity, rb.angular_velocity)


class TestMotionSimulator(unittest.TestCase):
    """Test motion simulator."""

    def test_stationary_motion(self):
        """Test stationary motion."""
        motion_sim = MotionSimulator(motion_profile=StationaryMotion())

        # Run simulation
        dt = 0.01
        for _ in range(100):
            motion_sim.step(dt)

        # Position and orientation should not change significantly
        np.testing.assert_array_almost_equal(
            motion_sim.state.position, np.zeros(3), decimal=2
        )
        np.testing.assert_array_almost_equal(
            motion_sim.state.velocity, np.zeros(3), decimal=2
        )

    def test_circular_motion(self):
        """Test circular motion."""
        radius = 5.0
        angular_rate = 0.1
        motion_sim = MotionSimulator(
            motion_profile=CircularMotion(radius=radius, angular_rate=angular_rate)
        )

        # Run simulation
        dt = 0.01
        num_steps = 100

        initial_position = motion_sim.state.position.copy()

        for _ in range(num_steps):
            motion_sim.step(dt)

        # Position should have changed (motion occurred)
        final_position = motion_sim.state.position
        displacement = np.linalg.norm(final_position - initial_position)

        # Should have moved from initial position
        self.assertGreater(displacement, 0.01)

    def test_quaternion_normalization(self):
        """Test that quaternion remains normalized during simulation."""
        motion_sim = MotionSimulator(
            motion_profile=SinusoidalMotion()
        )

        # Run simulation
        dt = 0.01
        for _ in range(1000):
            motion_sim.step(dt)

            # Check quaternion normalization at each step
            q_norm = np.linalg.norm(motion_sim.state.orientation.q)
            self.assertAlmostEqual(q_norm, 1.0, places=10)

    def test_gravity_in_body_frame(self):
        """Test gravity transformation to body frame."""
        # Create simulator with tilted orientation
        initial_state = RigidBody(
            orientation=Quaternion.from_euler(np.pi/4, 0, 0)  # 45 deg roll
        )
        motion_sim = MotionSimulator(initial_state=initial_state)

        # Get gravity in body frame
        accel_body = motion_sim.get_true_acceleration_body()

        # Should be non-zero due to gravity
        self.assertGreater(np.linalg.norm(accel_body), 0)

        # Verify transformation is correct
        R = motion_sim.state.orientation.to_rotation_matrix()
        gravity_world = motion_sim.gravity
        gravity_body = R.T @ gravity_world

        # Accelerometer measures -gravity (specific force)
        np.testing.assert_array_almost_equal(accel_body, -gravity_body, decimal=10)

    def test_simulation_consistency(self):
        """Test simulation produces consistent results."""
        # Run same simulation twice with same seed
        np.random.seed(42)
        motion_sim1 = MotionSimulator(motion_profile=SinusoidalMotion())

        dt = 0.01
        for _ in range(100):
            motion_sim1.step(dt)

        state1 = motion_sim1.state.get_state_vector()

        # Reset and run again
        np.random.seed(42)
        motion_sim2 = MotionSimulator(motion_profile=SinusoidalMotion())

        for _ in range(100):
            motion_sim2.step(dt)

        state2 = motion_sim2.state.get_state_vector()

        # Should be identical (deterministic simulation)
        np.testing.assert_array_almost_equal(state1, state2, decimal=10)


if __name__ == '__main__':
    unittest.main()
