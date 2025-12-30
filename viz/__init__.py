"""
Visualization Module

This module provides comprehensive plotting and real-time visualization
capabilities for IMU data and filter outputs.
"""

from viz.plots import (
    plot_3d_orientation,
    plot_euler_angles,
    plot_quaternions,
    plot_sensor_data,
    plot_bias_drift,
    plot_covariance_trace,
    plot_innovation,
    plot_filter_comparison,
    plot_rmse_comparison,
    compute_rmse
)

from viz.realtime import (
    RealtimePlotter,
    Realtime3DOrientationPlotter,
    CombinedRealtimePlotter
)

__all__ = [
    # Static plots
    'plot_3d_orientation',
    'plot_euler_angles',
    'plot_quaternions',
    'plot_sensor_data',
    'plot_bias_drift',
    'plot_covariance_trace',
    'plot_innovation',
    'plot_filter_comparison',
    'plot_rmse_comparison',
    'compute_rmse',
    # Real-time plots
    'RealtimePlotter',
    'Realtime3DOrientationPlotter',
    'CombinedRealtimePlotter'
]
