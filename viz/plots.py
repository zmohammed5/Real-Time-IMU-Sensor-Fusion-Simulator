"""
Visualization Utilities

This module provides comprehensive plotting capabilities for:
- 3D orientation visualization
- Time series plots
- Quaternion and Euler angle evolution
- Bias drift
- Covariance traces
- Innovation plots
- Filter comparison
- Performance metrics
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from typing import Dict, List, Optional, Tuple
from sim.quaternion import Quaternion


def plot_3d_orientation(q: np.ndarray,
                       ax: Optional[Axes3D] = None,
                       title: str = "3D Orientation",
                       frame_size: float = 1.0) -> Axes3D:
    """
    Plot 3D coordinate frame showing orientation.

    Args:
        q: Quaternion [w, x, y, z]
        ax: Matplotlib 3D axis (created if None)
        title: Plot title
        frame_size: Size of coordinate frame

    Returns:
        3D axis object
    """
    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')

    # Convert quaternion to rotation matrix
    q_obj = Quaternion.from_array(q)
    R = q_obj.to_rotation_matrix()

    # Origin
    origin = np.zeros(3)

    # Body frame axes (rotated)
    x_axis = R @ np.array([frame_size, 0, 0])
    y_axis = R @ np.array([0, frame_size, 0])
    z_axis = R @ np.array([0, 0, frame_size])

    # Plot body frame
    ax.quiver(*origin, *x_axis, color='r', arrow_length_ratio=0.2, linewidth=2, label='X (forward)')
    ax.quiver(*origin, *y_axis, color='g', arrow_length_ratio=0.2, linewidth=2, label='Y (right)')
    ax.quiver(*origin, *z_axis, color='b', arrow_length_ratio=0.2, linewidth=2, label='Z (down)')

    # Plot world frame (reference)
    alpha = 0.3
    ax.quiver(*origin, frame_size, 0, 0, color='r', arrow_length_ratio=0.2, alpha=alpha, linestyle='--')
    ax.quiver(*origin, 0, frame_size, 0, color='g', arrow_length_ratio=0.2, alpha=alpha, linestyle='--')
    ax.quiver(*origin, 0, 0, frame_size, color='b', arrow_length_ratio=0.2, alpha=alpha, linestyle='--')

    # Set axis properties
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)

    # Set equal aspect ratio
    max_range = frame_size * 1.2
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])

    ax.legend()

    return ax


def plot_euler_angles(time: np.ndarray,
                      euler_angles: np.ndarray,
                      title: str = "Euler Angles",
                      true_euler: Optional[np.ndarray] = None,
                      fig: Optional[Figure] = None) -> Figure:
    """
    Plot Euler angles over time.

    Args:
        time: Time array (s)
        euler_angles: Euler angles array (N, 3) - [roll, pitch, yaw] in radians
        title: Plot title
        true_euler: True Euler angles for comparison (optional)
        fig: Matplotlib figure (created if None)

    Returns:
        Figure object
    """
    if fig is None:
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    else:
        axes = fig.subplots(3, 1, sharex=True)

    labels = ['Roll', 'Pitch', 'Yaw']
    colors = ['r', 'g', 'b']

    for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
        ax.plot(time, np.rad2deg(euler_angles[:, i]), color=color, label=f'{label} (estimated)', linewidth=2)

        if true_euler is not None:
            ax.plot(time, np.rad2deg(true_euler[:, i]), 'k--', label=f'{label} (true)', linewidth=1, alpha=0.7)

        ax.set_ylabel(f'{label} (deg)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(title)
    plt.tight_layout()

    return fig


def plot_quaternions(time: np.ndarray,
                    quaternions: np.ndarray,
                    title: str = "Quaternion Evolution",
                    true_quaternions: Optional[np.ndarray] = None,
                    fig: Optional[Figure] = None) -> Figure:
    """
    Plot quaternion components over time.

    Args:
        time: Time array (s)
        quaternions: Quaternion array (N, 4) - [w, x, y, z]
        title: Plot title
        true_quaternions: True quaternions for comparison (optional)
        fig: Matplotlib figure (created if None)

    Returns:
        Figure object
    """
    if fig is None:
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    else:
        axes = fig.subplots(4, 1, sharex=True)

    labels = ['w', 'x', 'y', 'z']
    colors = ['k', 'r', 'g', 'b']

    for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
        ax.plot(time, quaternions[:, i], color=color, label=f'q_{label} (estimated)', linewidth=2)

        if true_quaternions is not None:
            ax.plot(time, true_quaternions[:, i], 'k--', label=f'q_{label} (true)', linewidth=1, alpha=0.7)

        ax.set_ylabel(f'q_{label}')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(title)
    plt.tight_layout()

    return fig


def plot_sensor_data(time: np.ndarray,
                    accel: np.ndarray,
                    gyro: np.ndarray,
                    mag: np.ndarray,
                    fig: Optional[Figure] = None) -> Figure:
    """
    Plot IMU sensor measurements.

    Args:
        time: Time array (s)
        accel: Accelerometer data (N, 3) in m/s²
        gyro: Gyroscope data (N, 3) in rad/s
        mag: Magnetometer data (N, 3) in μT
        fig: Matplotlib figure (created if None)

    Returns:
        Figure object
    """
    if fig is None:
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    else:
        axes = fig.subplots(3, 1, sharex=True)

    # Accelerometer
    axes[0].plot(time, accel[:, 0], 'r', label='X', linewidth=1.5)
    axes[0].plot(time, accel[:, 1], 'g', label='Y', linewidth=1.5)
    axes[0].plot(time, accel[:, 2], 'b', label='Z', linewidth=1.5)
    axes[0].set_ylabel('Accel (m/s²)')
    axes[0].set_title('Accelerometer')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    # Gyroscope
    axes[1].plot(time, np.rad2deg(gyro[:, 0]), 'r', label='X', linewidth=1.5)
    axes[1].plot(time, np.rad2deg(gyro[:, 1]), 'g', label='Y', linewidth=1.5)
    axes[1].plot(time, np.rad2deg(gyro[:, 2]), 'b', label='Z', linewidth=1.5)
    axes[1].set_ylabel('Gyro (deg/s)')
    axes[1].set_title('Gyroscope')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)

    # Magnetometer
    axes[2].plot(time, mag[:, 0], 'r', label='X', linewidth=1.5)
    axes[2].plot(time, mag[:, 1], 'g', label='Y', linewidth=1.5)
    axes[2].plot(time, mag[:, 2], 'b', label='Z', linewidth=1.5)
    axes[2].set_ylabel('Mag (μT)')
    axes[2].set_title('Magnetometer')
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time (s)')
    plt.tight_layout()

    return fig


def plot_bias_drift(time: np.ndarray,
                   bias: np.ndarray,
                   bias_estimate: Optional[np.ndarray] = None,
                   title: str = "Gyroscope Bias Drift",
                   fig: Optional[Figure] = None) -> Figure:
    """
    Plot bias drift over time.

    Args:
        time: Time array (s)
        bias: True bias (N, 3) in rad/s
        bias_estimate: Estimated bias (optional)
        title: Plot title
        fig: Matplotlib figure (created if None)

    Returns:
        Figure object
    """
    if fig is None:
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    else:
        axes = fig.subplots(3, 1, sharex=True)

    labels = ['X', 'Y', 'Z']
    colors = ['r', 'g', 'b']

    for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
        ax.plot(time, np.rad2deg(bias[:, i]), color=color, label=f'{label} (true)', linewidth=2)

        if bias_estimate is not None:
            ax.plot(time, np.rad2deg(bias_estimate[:, i]), 'k--', label=f'{label} (estimated)', linewidth=1.5)

        ax.set_ylabel(f'Bias {label} (deg/s)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(title)
    plt.tight_layout()

    return fig


def plot_covariance_trace(time: np.ndarray,
                          P_trace: np.ndarray,
                          title: str = "Covariance Trace",
                          fig: Optional[Figure] = None) -> Figure:
    """
    Plot covariance matrix trace over time.

    Args:
        time: Time array (s)
        P_trace: Covariance trace values
        title: Plot title
        fig: Matplotlib figure (created if None)

    Returns:
        Figure object
    """
    if fig is None:
        fig, ax = plt.subplots(figsize=(12, 4))
    else:
        ax = fig.add_subplot(111)

    ax.plot(time, P_trace, 'b', linewidth=2)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Trace(P)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    return fig


def plot_innovation(time: np.ndarray,
                   innovation_accel: np.ndarray,
                   innovation_mag: Optional[np.ndarray] = None,
                   fig: Optional[Figure] = None) -> Figure:
    """
    Plot innovation (measurement residuals) over time.

    Args:
        time: Time array (s)
        innovation_accel: Accelerometer innovation (N, 3)
        innovation_mag: Magnetometer innovation (N, 3) (optional)
        fig: Matplotlib figure (created if None)

    Returns:
        Figure object
    """
    num_plots = 2 if innovation_mag is not None else 1

    if fig is None:
        fig, axes = plt.subplots(num_plots, 1, figsize=(12, 4 * num_plots), sharex=True)
    else:
        axes = fig.subplots(num_plots, 1, sharex=True)

    if num_plots == 1:
        axes = [axes]

    # Accelerometer innovation
    axes[0].plot(time, innovation_accel[:, 0], 'r', label='X', alpha=0.7)
    axes[0].plot(time, innovation_accel[:, 1], 'g', label='Y', alpha=0.7)
    axes[0].plot(time, innovation_accel[:, 2], 'b', label='Z', alpha=0.7)
    axes[0].set_ylabel('Innovation')
    axes[0].set_title('Accelerometer Innovation')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    # Magnetometer innovation
    if innovation_mag is not None:
        axes[1].plot(time, innovation_mag[:, 0], 'r', label='X', alpha=0.7)
        axes[1].plot(time, innovation_mag[:, 1], 'g', label='Y', alpha=0.7)
        axes[1].plot(time, innovation_mag[:, 2], 'b', label='Z', alpha=0.7)
        axes[1].set_ylabel('Innovation')
        axes[1].set_title('Magnetometer Innovation')
        axes[1].legend(loc='upper right')
        axes[1].grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time (s)')
    plt.tight_layout()

    return fig


def plot_filter_comparison(time: np.ndarray,
                           euler_true: np.ndarray,
                           euler_complementary: np.ndarray,
                           euler_ekf: np.ndarray,
                           euler_ukf: np.ndarray,
                           fig: Optional[Figure] = None) -> Figure:
    """
    Plot comparison of different filters.

    Args:
        time: Time array (s)
        euler_true: True Euler angles (N, 3)
        euler_complementary: Complementary filter estimates
        euler_ekf: EKF estimates
        euler_ukf: UKF estimates
        fig: Matplotlib figure (created if None)

    Returns:
        Figure object
    """
    if fig is None:
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    else:
        axes = fig.subplots(3, 1, sharex=True)

    labels = ['Roll', 'Pitch', 'Yaw']

    for i, (ax, label) in enumerate(zip(axes, labels)):
        ax.plot(time, np.rad2deg(euler_true[:, i]), 'k-', label='True', linewidth=2, alpha=0.7)
        ax.plot(time, np.rad2deg(euler_complementary[:, i]), 'b-', label='Complementary', linewidth=1.5, alpha=0.8)
        ax.plot(time, np.rad2deg(euler_ekf[:, i]), 'r-', label='EKF', linewidth=1.5, alpha=0.8)
        ax.plot(time, np.rad2deg(euler_ukf[:, i]), 'g-', label='UKF', linewidth=1.5, alpha=0.8)

        ax.set_ylabel(f'{label} (deg)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle('Filter Comparison')
    plt.tight_layout()

    return fig


def compute_rmse(estimated: np.ndarray, true: np.ndarray) -> float:
    """
    Compute Root Mean Square Error.

    Args:
        estimated: Estimated values
        true: True values

    Returns:
        RMSE value
    """
    return np.sqrt(np.mean((estimated - true)**2))


def plot_rmse_comparison(rmse_dict: Dict[str, np.ndarray],
                        fig: Optional[Figure] = None) -> Figure:
    """
    Plot RMSE comparison bar chart.

    Args:
        rmse_dict: Dictionary with filter names as keys and RMSE arrays as values
        fig: Matplotlib figure (created if None)

    Returns:
        Figure object
    """
    if fig is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        ax = fig.add_subplot(111)

    filters = list(rmse_dict.keys())
    angles = ['Roll', 'Pitch', 'Yaw']

    x = np.arange(len(angles))
    width = 0.8 / len(filters)

    for i, filter_name in enumerate(filters):
        offset = (i - len(filters)/2 + 0.5) * width
        ax.bar(x + offset, rmse_dict[filter_name], width, label=filter_name)

    ax.set_xlabel('Angle')
    ax.set_ylabel('RMSE (degrees)')
    ax.set_title('Filter Performance Comparison (RMSE)')
    ax.set_xticks(x)
    ax.set_xticklabels(angles)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    return fig
