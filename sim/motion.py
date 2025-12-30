"""
Motion Model and Rigid Body Kinematics

This module implements 6-DOF rigid body motion with:
- Quaternion-based orientation
- Position and velocity tracking
- Angular velocity (body frame)
- Configurable motion profiles
- Gravity and magnetic field modeling

Equations of Motion:
- Position: dp/dt = v
- Velocity: dv/dt = a (in world frame)
- Orientation: dq/dt = 0.5 * Ω(ω) * q
- Angular velocity: dω/dt = α (in body frame)
"""

import numpy as np
from typing import Optional, Callable, Dict, Any, List, Tuple
from sim.quaternion import (
    Quaternion, quaternion_integrate, quaternion_normalize,
    quaternion_derivative
)


class RigidBody:
    """6-DOF rigid body state representation."""

    def __init__(self,
                 position: np.ndarray = np.zeros(3),
                 velocity: np.ndarray = np.zeros(3),
                 orientation: Optional[Quaternion] = None,
                 angular_velocity: np.ndarray = np.zeros(3)):
        """
        Initialize rigid body state.

        Args:
            position: Position in world frame (m)
            velocity: Velocity in world frame (m/s)
            orientation: Orientation quaternion (world to body)
            angular_velocity: Angular velocity in body frame (rad/s)
        """
        self.position = np.array(position, dtype=np.float64)
        self.velocity = np.array(velocity, dtype=np.float64)
        self.orientation = orientation if orientation else Quaternion()
        self.angular_velocity = np.array(angular_velocity, dtype=np.float64)

        # Ensure quaternion is normalized
        self.orientation.normalize()

    def get_state_vector(self) -> np.ndarray:
        """
        Get complete state as vector.

        Returns:
            State vector [position(3), velocity(3), quaternion(4), angular_velocity(3)]
        """
        return np.concatenate([
            self.position,
            self.velocity,
            self.orientation.q,
            self.angular_velocity
        ])

    def set_state_vector(self, state: np.ndarray):
        """
        Set state from vector.

        Args:
            state: State vector [position(3), velocity(3), quaternion(4), angular_velocity(3)]
        """
        self.position = state[0:3]
        self.velocity = state[3:6]
        self.orientation = Quaternion.from_array(state[6:10])
        self.orientation.normalize()
        self.angular_velocity = state[10:13]

    def copy(self) -> 'RigidBody':
        """Create a copy of the rigid body state."""
        return RigidBody(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            orientation=Quaternion.from_array(self.orientation.q.copy()),
            angular_velocity=self.angular_velocity.copy()
        )


class MotionProfile:
    """Base class for motion profiles."""

    def get_acceleration(self, t: float, state: RigidBody) -> np.ndarray:
        """
        Get linear acceleration at time t.

        Args:
            t: Current time (s)
            state: Current rigid body state

        Returns:
            Acceleration in world frame (m/s²)
        """
        raise NotImplementedError

    def get_angular_acceleration(self, t: float, state: RigidBody) -> np.ndarray:
        """
        Get angular acceleration at time t.

        Args:
            t: Current time (s)
            state: Current rigid body state

        Returns:
            Angular acceleration in body frame (rad/s²)
        """
        raise NotImplementedError


class StationaryMotion(MotionProfile):
    """Stationary motion (no acceleration)."""

    def get_acceleration(self, t: float, state: RigidBody) -> np.ndarray:
        return np.zeros(3)

    def get_angular_acceleration(self, t: float, state: RigidBody) -> np.ndarray:
        return np.zeros(3)


class CircularMotion(MotionProfile):
    """Circular motion in horizontal plane."""

    def __init__(self, radius: float = 5.0, angular_rate: float = 0.1):
        """
        Initialize circular motion.

        Args:
            radius: Circle radius (m)
            angular_rate: Angular rate (rad/s)
        """
        self.radius = radius
        self.omega = angular_rate

    def get_acceleration(self, t: float, state: RigidBody) -> np.ndarray:
        """Centripetal acceleration."""
        # Circular motion: a = -ω² * r
        v_tangential = self.omega * self.radius
        a_centripetal = v_tangential**2 / self.radius

        # Direction towards center
        angle = self.omega * t
        a_x = -a_centripetal * np.cos(angle)
        a_y = -a_centripetal * np.sin(angle)

        return np.array([a_x, a_y, 0.0])

    def get_angular_acceleration(self, t: float, state: RigidBody) -> np.ndarray:
        """Constant yaw rate."""
        return np.zeros(3)


class SinusoidalMotion(MotionProfile):
    """Sinusoidal motion profile for smooth oscillations."""

    def __init__(self,
                 amplitude: np.ndarray = np.array([1.0, 1.0, 0.5]),
                 frequency: np.ndarray = np.array([0.1, 0.15, 0.2]),
                 angular_amplitude: np.ndarray = np.array([0.2, 0.2, 0.1]),
                 angular_frequency: np.ndarray = np.array([0.3, 0.25, 0.35])):
        """
        Initialize sinusoidal motion.

        Args:
            amplitude: Linear acceleration amplitude (m/s²)
            frequency: Linear frequency (Hz)
            angular_amplitude: Angular acceleration amplitude (rad/s²)
            angular_frequency: Angular frequency (Hz)
        """
        self.amp = np.array(amplitude)
        self.freq = np.array(frequency) * 2 * np.pi
        self.ang_amp = np.array(angular_amplitude)
        self.ang_freq = np.array(angular_frequency) * 2 * np.pi

    def get_acceleration(self, t: float, state: RigidBody) -> np.ndarray:
        """Sinusoidal acceleration."""
        return self.amp * np.sin(self.freq * t)

    def get_angular_acceleration(self, t: float, state: RigidBody) -> np.ndarray:
        """Sinusoidal angular acceleration."""
        return self.ang_amp * np.sin(self.ang_freq * t)


class CustomMotion(MotionProfile):
    """Custom motion defined by user functions."""

    def __init__(self,
                 accel_func: Callable[[float, RigidBody], np.ndarray],
                 angular_accel_func: Callable[[float, RigidBody], np.ndarray]):
        """
        Initialize custom motion.

        Args:
            accel_func: Function(t, state) -> acceleration
            angular_accel_func: Function(t, state) -> angular_acceleration
        """
        self.accel_func = accel_func
        self.angular_accel_func = angular_accel_func

    def get_acceleration(self, t: float, state: RigidBody) -> np.ndarray:
        return self.accel_func(t, state)

    def get_angular_acceleration(self, t: float, state: RigidBody) -> np.ndarray:
        return self.angular_accel_func(t, state)


class MotionSimulator:
    """Simulates rigid body motion with configurable profiles."""

    def __init__(self,
                 initial_state: Optional[RigidBody] = None,
                 motion_profile: Optional[MotionProfile] = None,
                 gravity: np.ndarray = np.array([0, 0, -9.81]),
                 magnetic_field: np.ndarray = np.array([21.0, 0.0, -48.0])):
        """
        Initialize motion simulator.

        Args:
            initial_state: Initial rigid body state
            motion_profile: Motion profile for accelerations
            gravity: Gravity vector in world frame (m/s²)
            magnetic_field: Magnetic field in world frame (μT)
        """
        self.state = initial_state if initial_state else RigidBody()
        self.motion_profile = motion_profile if motion_profile else StationaryMotion()
        self.gravity = np.array(gravity, dtype=np.float64)
        self.magnetic_field = np.array(magnetic_field, dtype=np.float64)

        self.time = 0.0
        self.history: List[Tuple[float, RigidBody]] = []

    def step(self, dt: float):
        """
        Advance simulation by one time step using RK4 integration.

        Args:
            dt: Time step (s)
        """
        # Runge-Kutta 4th order integration
        k1 = self._compute_derivative(self.time, self.state)
        k2 = self._compute_derivative(self.time + dt/2, self._add_derivative(self.state, k1, dt/2))
        k3 = self._compute_derivative(self.time + dt/2, self._add_derivative(self.state, k2, dt/2))
        k4 = self._compute_derivative(self.time + dt, self._add_derivative(self.state, k3, dt))

        # Weighted average
        derivative = (k1 + 2*k2 + 2*k3 + k4) / 6.0

        # Update state
        new_state_vec = self.state.get_state_vector() + derivative * dt
        self.state.set_state_vector(new_state_vec)

        # Ensure quaternion normalization
        self.state.orientation.normalize()

        # Update time
        self.time += dt

        # Store history
        self.history.append((self.time, self.state.copy()))

    def _compute_derivative(self, t: float, state: RigidBody) -> np.ndarray:
        """
        Compute state derivative.

        Args:
            t: Time
            state: Current state

        Returns:
            State derivative [dp/dt, dv/dt, dq/dt, dω/dt]
        """
        # Position derivative: dp/dt = v
        dp_dt = state.velocity

        # Velocity derivative: dv/dt = a (from motion profile)
        dv_dt = self.motion_profile.get_acceleration(t, state)

        # Quaternion derivative: dq/dt = 0.5 * Ω(ω) * q
        dq_dt = quaternion_derivative(state.orientation.q, state.angular_velocity)

        # Angular velocity derivative: dω/dt = α (from motion profile)
        dw_dt = self.motion_profile.get_angular_acceleration(t, state)

        return np.concatenate([dp_dt, dv_dt, dq_dt, dw_dt])

    def _add_derivative(self, state: RigidBody, derivative: np.ndarray, dt: float) -> RigidBody:
        """
        Add derivative to state for RK4 intermediate steps.

        Args:
            state: Current state
            derivative: State derivative
            dt: Time step

        Returns:
            New state
        """
        new_state_vec = state.get_state_vector() + derivative * dt
        new_state = RigidBody()
        new_state.set_state_vector(new_state_vec)
        return new_state

    def get_true_acceleration_body(self) -> np.ndarray:
        """
        Get true specific force (what accelerometer measures) in body frame.

        Accelerometer measures: a_meas = R^T * (a_true - g)
        where R is rotation matrix from body to world.

        Returns:
            Specific force in body frame (m/s²)
        """
        # Get total acceleration in world frame
        a_world = self.motion_profile.get_acceleration(self.time, self.state)

        # Specific force = total acceleration - gravity
        specific_force_world = a_world - self.gravity

        # Transform to body frame
        R = self.state.orientation.to_rotation_matrix()
        specific_force_body = R.T @ specific_force_world

        return specific_force_body

    def get_true_angular_velocity_body(self) -> np.ndarray:
        """
        Get true angular velocity in body frame.

        Returns:
            Angular velocity in body frame (rad/s)
        """
        return self.state.angular_velocity

    def get_true_magnetic_field_body(self) -> np.ndarray:
        """
        Get magnetic field in body frame.

        Returns:
            Magnetic field in body frame (μT)
        """
        R = self.state.orientation.to_rotation_matrix()
        return R.T @ self.magnetic_field

    def get_orientation_euler(self) -> Tuple[float, float, float]:
        """
        Get orientation as Euler angles.

        Returns:
            (roll, pitch, yaw) in radians
        """
        return self.state.orientation.to_euler()

    def get_orientation_quaternion(self) -> np.ndarray:
        """
        Get orientation as quaternion.

        Returns:
            Quaternion [w, x, y, z]
        """
        return self.state.orientation.q

    def reset(self, initial_state: Optional[RigidBody] = None):
        """
        Reset simulator to initial state.

        Args:
            initial_state: New initial state (or default if None)
        """
        self.state = initial_state if initial_state else RigidBody()
        self.time = 0.0
        self.history.clear()

    def get_history(self) -> List[Tuple[float, RigidBody]]:
        """Get simulation history."""
        return self.history
