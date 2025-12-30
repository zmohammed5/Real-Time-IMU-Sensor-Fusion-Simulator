"""
Real-Time Visualization

This module provides real-time plotting capabilities for live IMU data
and filter outputs using matplotlib animation.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
from typing import Optional, Callable, List
from collections import deque


class RealtimePlotter:
    """Real-time plotter for IMU and filter data."""

    def __init__(self,
                 window_size: int = 100,
                 update_interval: int = 50):
        """
        Initialize real-time plotter.

        Args:
            window_size: Number of samples to display
            update_interval: Update interval in milliseconds
        """
        self.window_size = window_size
        self.update_interval = update_interval

        # Data buffers (using deque for efficient pop/append)
        self.time_buffer = deque(maxlen=window_size)
        self.euler_buffer = deque(maxlen=window_size)
        self.gyro_buffer = deque(maxlen=window_size)
        self.accel_buffer = deque(maxlen=window_size)

        # Figure and axes
        self.fig = None
        self.axes = None
        self.lines = {}

        self._setup_plot()

    def _setup_plot(self):
        """Setup the plot layout."""
        self.fig, self.axes = plt.subplots(3, 1, figsize=(12, 9))
        self.fig.suptitle('Real-Time IMU and Attitude Estimation')

        # Euler angles plot
        ax_euler = self.axes[0]
        ax_euler.set_title('Attitude (Euler Angles)')
        ax_euler.set_ylabel('Angle (deg)')
        ax_euler.grid(True, alpha=0.3)
        self.lines['roll'], = ax_euler.plot([], [], 'r-', label='Roll', linewidth=2)
        self.lines['pitch'], = ax_euler.plot([], [], 'g-', label='Pitch', linewidth=2)
        self.lines['yaw'], = ax_euler.plot([], [], 'b-', label='Yaw', linewidth=2)
        ax_euler.legend(loc='upper right')
        ax_euler.set_ylim(-180, 180)

        # Gyroscope plot
        ax_gyro = self.axes[1]
        ax_gyro.set_title('Gyroscope')
        ax_gyro.set_ylabel('Angular Rate (deg/s)')
        ax_gyro.grid(True, alpha=0.3)
        self.lines['gyro_x'], = ax_gyro.plot([], [], 'r-', label='X', alpha=0.7)
        self.lines['gyro_y'], = ax_gyro.plot([], [], 'g-', label='Y', alpha=0.7)
        self.lines['gyro_z'], = ax_gyro.plot([], [], 'b-', label='Z', alpha=0.7)
        ax_gyro.legend(loc='upper right')

        # Accelerometer plot
        ax_accel = self.axes[2]
        ax_accel.set_title('Accelerometer')
        ax_accel.set_ylabel('Acceleration (m/s²)')
        ax_accel.set_xlabel('Time (s)')
        ax_accel.grid(True, alpha=0.3)
        self.lines['accel_x'], = ax_accel.plot([], [], 'r-', label='X', alpha=0.7)
        self.lines['accel_y'], = ax_accel.plot([], [], 'g-', label='Y', alpha=0.7)
        self.lines['accel_z'], = ax_accel.plot([], [], 'b-', label='Z', alpha=0.7)
        ax_accel.legend(loc='upper right')

        plt.tight_layout()

    def update_data(self,
                   time: float,
                   euler: np.ndarray,
                   gyro: np.ndarray,
                   accel: np.ndarray):
        """
        Update data buffers with new measurements.

        Args:
            time: Current time (s)
            euler: Euler angles [roll, pitch, yaw] (rad)
            gyro: Gyroscope measurement (rad/s)
            accel: Accelerometer measurement (m/s²)
        """
        self.time_buffer.append(time)
        self.euler_buffer.append(euler.copy())
        self.gyro_buffer.append(gyro.copy())
        self.accel_buffer.append(accel.copy())

    def _update_plot(self, frame):
        """Update plot (called by animation)."""
        if len(self.time_buffer) == 0:
            return list(self.lines.values())

        # Convert buffers to arrays
        time_array = np.array(self.time_buffer)
        euler_array = np.array(self.euler_buffer)
        gyro_array = np.array(self.gyro_buffer)
        accel_array = np.array(self.accel_buffer)

        # Update Euler angles
        self.lines['roll'].set_data(time_array, np.rad2deg(euler_array[:, 0]))
        self.lines['pitch'].set_data(time_array, np.rad2deg(euler_array[:, 1]))
        self.lines['yaw'].set_data(time_array, np.rad2deg(euler_array[:, 2]))

        # Update gyroscope
        self.lines['gyro_x'].set_data(time_array, np.rad2deg(gyro_array[:, 0]))
        self.lines['gyro_y'].set_data(time_array, np.rad2deg(gyro_array[:, 1]))
        self.lines['gyro_z'].set_data(time_array, np.rad2deg(gyro_array[:, 2]))

        # Update accelerometer
        self.lines['accel_x'].set_data(time_array, accel_array[:, 0])
        self.lines['accel_y'].set_data(time_array, accel_array[:, 1])
        self.lines['accel_z'].set_data(time_array, accel_array[:, 2])

        # Auto-scale x-axis
        for ax in self.axes:
            ax.set_xlim(time_array[0], time_array[-1])

        # Auto-scale y-axis for gyro and accel
        for i, ax in enumerate(self.axes[1:], start=1):
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)

        return list(self.lines.values())

    def start_animation(self) -> FuncAnimation:
        """
        Start the animation.

        Returns:
            FuncAnimation object
        """
        anim = FuncAnimation(
            self.fig,
            self._update_plot,
            interval=self.update_interval,
            blit=True,
            cache_frame_data=False
        )

        return anim

    def show(self):
        """Display the plot."""
        plt.show()


class Realtime3DOrientationPlotter:
    """Real-time 3D orientation visualization."""

    def __init__(self, update_interval: int = 50):
        """
        Initialize 3D orientation plotter.

        Args:
            update_interval: Update interval in milliseconds
        """
        self.update_interval = update_interval
        self.current_quaternion = np.array([1, 0, 0, 0])

        # Setup plot
        self.fig = plt.figure(figsize=(10, 10))
        self.ax = self.fig.add_subplot(111, projection='3d')

        self._setup_plot()

    def _setup_plot(self):
        """Setup the 3D plot."""
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')
        self.ax.set_title('Real-Time 3D Orientation')

        max_range = 1.5
        self.ax.set_xlim([-max_range, max_range])
        self.ax.set_ylim([-max_range, max_range])
        self.ax.set_zlim([-max_range, max_range])

        # Initialize empty quivers
        self.quivers = []

    def update_quaternion(self, q: np.ndarray):
        """
        Update current quaternion.

        Args:
            q: Quaternion [w, x, y, z]
        """
        self.current_quaternion = q.copy()

    def _update_plot(self, frame):
        """Update 3D plot (called by animation)."""
        # Clear previous quivers
        for quiver in self.quivers:
            quiver.remove()
        self.quivers.clear()

        # Convert quaternion to rotation matrix
        from sim.quaternion import Quaternion
        q_obj = Quaternion.from_array(self.current_quaternion)
        R = q_obj.to_rotation_matrix()

        # Origin
        origin = np.zeros(3)
        frame_size = 1.0

        # Body frame axes
        x_axis = R @ np.array([frame_size, 0, 0])
        y_axis = R @ np.array([0, frame_size, 0])
        z_axis = R @ np.array([0, 0, frame_size])

        # Plot body frame
        q1 = self.ax.quiver(*origin, *x_axis, color='r', arrow_length_ratio=0.2, linewidth=3, label='X')
        q2 = self.ax.quiver(*origin, *y_axis, color='g', arrow_length_ratio=0.2, linewidth=3, label='Y')
        q3 = self.ax.quiver(*origin, *z_axis, color='b', arrow_length_ratio=0.2, linewidth=3, label='Z')

        self.quivers.extend([q1, q2, q3])

        # Plot world frame (reference) - faint
        alpha = 0.2
        q4 = self.ax.quiver(*origin, frame_size, 0, 0, color='r', arrow_length_ratio=0.2, alpha=alpha, linestyle='--')
        q5 = self.ax.quiver(*origin, 0, frame_size, 0, color='g', arrow_length_ratio=0.2, alpha=alpha, linestyle='--')
        q6 = self.ax.quiver(*origin, 0, 0, frame_size, color='b', arrow_length_ratio=0.2, alpha=alpha, linestyle='--')

        self.quivers.extend([q4, q5, q6])

        return self.quivers

    def start_animation(self) -> FuncAnimation:
        """
        Start the animation.

        Returns:
            FuncAnimation object
        """
        anim = FuncAnimation(
            self.fig,
            self._update_plot,
            interval=self.update_interval,
            blit=False
        )

        return anim

    def show(self):
        """Display the plot."""
        plt.show()


class CombinedRealtimePlotter:
    """Combined real-time plotter with both time series and 3D orientation."""

    def __init__(self,
                 window_size: int = 100,
                 update_interval: int = 50):
        """
        Initialize combined plotter.

        Args:
            window_size: Number of samples to display in time series
            update_interval: Update interval in milliseconds
        """
        self.window_size = window_size
        self.update_interval = update_interval

        # Data buffers
        self.time_buffer = deque(maxlen=window_size)
        self.euler_buffer = deque(maxlen=window_size)
        self.current_quaternion = np.array([1, 0, 0, 0])

        # Setup plot
        self.fig = plt.figure(figsize=(16, 8))
        self.ax_3d = self.fig.add_subplot(121, projection='3d')
        self.ax_euler = self.fig.add_subplot(122)

        self._setup_plot()

    def _setup_plot(self):
        """Setup the combined plot."""
        # 3D orientation
        self.ax_3d.set_xlabel('X')
        self.ax_3d.set_ylabel('Y')
        self.ax_3d.set_zlabel('Z')
        self.ax_3d.set_title('3D Orientation')

        max_range = 1.5
        self.ax_3d.set_xlim([-max_range, max_range])
        self.ax_3d.set_ylim([-max_range, max_range])
        self.ax_3d.set_zlim([-max_range, max_range])

        self.quivers = []

        # Euler angles
        self.ax_euler.set_title('Euler Angles')
        self.ax_euler.set_xlabel('Time (s)')
        self.ax_euler.set_ylabel('Angle (deg)')
        self.ax_euler.grid(True, alpha=0.3)
        self.ax_euler.set_ylim(-180, 180)

        self.line_roll, = self.ax_euler.plot([], [], 'r-', label='Roll', linewidth=2)
        self.line_pitch, = self.ax_euler.plot([], [], 'g-', label='Pitch', linewidth=2)
        self.line_yaw, = self.ax_euler.plot([], [], 'b-', label='Yaw', linewidth=2)
        self.ax_euler.legend(loc='upper right')

        plt.tight_layout()

    def update_data(self, time: float, quaternion: np.ndarray, euler: np.ndarray):
        """
        Update data.

        Args:
            time: Current time (s)
            quaternion: Quaternion [w, x, y, z]
            euler: Euler angles [roll, pitch, yaw] (rad)
        """
        self.time_buffer.append(time)
        self.euler_buffer.append(euler.copy())
        self.current_quaternion = quaternion.copy()

    def _update_plot(self, frame):
        """Update plot (called by animation)."""
        # Update 3D orientation
        for quiver in self.quivers:
            quiver.remove()
        self.quivers.clear()

        from sim.quaternion import Quaternion
        q_obj = Quaternion.from_array(self.current_quaternion)
        R = q_obj.to_rotation_matrix()

        origin = np.zeros(3)
        frame_size = 1.0

        x_axis = R @ np.array([frame_size, 0, 0])
        y_axis = R @ np.array([0, frame_size, 0])
        z_axis = R @ np.array([0, 0, frame_size])

        q1 = self.ax_3d.quiver(*origin, *x_axis, color='r', arrow_length_ratio=0.2, linewidth=3)
        q2 = self.ax_3d.quiver(*origin, *y_axis, color='g', arrow_length_ratio=0.2, linewidth=3)
        q3 = self.ax_3d.quiver(*origin, *z_axis, color='b', arrow_length_ratio=0.2, linewidth=3)

        self.quivers.extend([q1, q2, q3])

        # Update Euler angles
        if len(self.time_buffer) > 0:
            time_array = np.array(self.time_buffer)
            euler_array = np.array(self.euler_buffer)

            self.line_roll.set_data(time_array, np.rad2deg(euler_array[:, 0]))
            self.line_pitch.set_data(time_array, np.rad2deg(euler_array[:, 1]))
            self.line_yaw.set_data(time_array, np.rad2deg(euler_array[:, 2]))

            self.ax_euler.set_xlim(time_array[0], time_array[-1])

        return [*self.quivers, self.line_roll, self.line_pitch, self.line_yaw]

    def start_animation(self) -> FuncAnimation:
        """Start the animation."""
        anim = FuncAnimation(
            self.fig,
            self._update_plot,
            interval=self.update_interval,
            blit=False
        )

        return anim

    def show(self):
        """Display the plot."""
        plt.show()
