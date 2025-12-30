#!/usr/bin/env python3
"""
Basic Sensor Fusion Simulation Example

This script demonstrates:
- IMU sensor simulation with realistic errors
- Three fusion filters (Complementary, EKF, UKF)
- Performance comparison
- Comprehensive visualization
"""

import numpy as np
import matplotlib.pyplot as plt

from sim import (
    MotionSimulator,
    SinusoidalMotion,
    RigidBody,
    Quaternion,
    IMUSensor
)
from filters import (
    ComplementaryFilter,
    ExtendedKalmanFilter,
    UnscentedKalmanFilter
)
from viz import (
    plot_euler_angles,
    plot_quaternions,
    plot_sensor_data,
    plot_bias_drift,
    plot_covariance_trace,
    plot_filter_comparison,
    plot_rmse_comparison,
    compute_rmse
)


def main():
    """Run complete sensor fusion simulation."""

    print("=" * 70)
    print("REAL-TIME SENSOR FUSION SIMULATOR")
    print("IMU + EKF + UKF + Complementary Filter")
    print("=" * 70)
    print()

    # ========== SIMULATION PARAMETERS ==========
    duration = 30.0  # seconds
    sample_rate = 100.0  # Hz
    dt = 1.0 / sample_rate

    print("Simulation Parameters:")
    print(f"  Duration: {duration} s")
    print(f"  Sample Rate: {sample_rate} Hz")
    print(f"  Time Step: {dt*1000:.1f} ms")
    print()

    # ========== CREATE MOTION SIMULATOR ==========
    print("Setting up motion simulator...")

    # Initial state with some orientation
    initial_state = RigidBody(
        position=np.array([0, 0, 0]),
        orientation=Quaternion.from_euler(0.0, 0.0, 0.0),
        angular_velocity=np.array([0.0, 0.0, 0.0])
    )

    # Sinusoidal motion profile
    motion_profile = SinusoidalMotion(
        amplitude=np.array([1.0, 1.0, 0.5]),
        frequency=np.array([0.1, 0.15, 0.2]),
        angular_amplitude=np.array([0.3, 0.3, 0.2]),
        angular_frequency=np.array([0.2, 0.25, 0.3])
    )

    motion_sim = MotionSimulator(
        initial_state=initial_state,
        motion_profile=motion_profile
    )

    print("  Motion profile: Sinusoidal")
    print("  ✓ Motion simulator ready")
    print()

    # ========== CREATE IMU SENSOR ==========
    print("Setting up IMU sensor...")

    config = {'sample_rate': sample_rate}
    imu = IMUSensor(motion_sim, seed=42, config=config)

    print("  Sensor errors enabled:")
    print("    - Gaussian noise")
    print("    - Bias drift")
    print("    - Scale factor error")
    print("    - Misalignment")
    print("  ✓ IMU sensor ready")
    print()

    # ========== CREATE FILTERS ==========
    print("Setting up filters...")

    # Complementary Filter
    comp_filter = ComplementaryFilter(alpha=0.98, use_magnetometer=True)
    print("  ✓ Complementary Filter (α=0.98)")

    # Extended Kalman Filter
    ekf = ExtendedKalmanFilter(
        process_noise={'gyro': 1e-4, 'bias': 1e-6},
        measurement_noise={'accel': 0.1, 'mag': 1.0}
    )
    print("  ✓ Extended Kalman Filter")

    # Unscented Kalman Filter
    ukf = UnscentedKalmanFilter(
        process_noise={'gyro': 1e-4, 'bias': 1e-6},
        measurement_noise={'accel': 0.1, 'mag': 1.0},
        alpha=0.001,
        beta=2.0
    )
    print("  ✓ Unscented Kalman Filter")
    print()

    # ========== RUN SIMULATION ==========
    print("Running simulation...")
    num_steps = int(duration * sample_rate)

    # Progress tracking
    progress_interval = num_steps // 10

    for i in range(num_steps):
        # Progress indicator
        if i % progress_interval == 0:
            progress = (i / num_steps) * 100
            print(f"  Progress: {progress:.0f}%")

        # Update IMU
        measurements = imu.update()

        # Extract measurements
        gyro = measurements['gyroscope']
        accel = measurements['accelerometer']
        mag = measurements['magnetometer']

        # Update filters
        comp_filter.update(gyro, accel, mag, dt)
        ekf.update(gyro, accel, mag, dt)
        ukf.update(gyro, accel, mag, dt)

    print("  Progress: 100%")
    print("  ✓ Simulation complete")
    print()

    # ========== EXTRACT DATA ==========
    print("Processing results...")

    # IMU data
    imu_history = imu.get_history_arrays()

    # True orientation from motion simulator
    motion_history = motion_sim.get_history()
    true_euler = np.array([state.orientation.to_euler() for _, state in motion_history])

    # Filter estimates
    comp_history = comp_filter.get_history()
    ekf_history = ekf.get_history()
    ukf_history = ukf.get_history()

    print("  ✓ Data extracted")
    print()

    # ========== COMPUTE METRICS ==========
    print("Computing performance metrics...")

    # Time arrays
    time = imu_history['time']

    # RMSE computation
    def compute_euler_rmse(estimated, true):
        # Handle angle wrapping
        diff = estimated - true
        diff = np.arctan2(np.sin(diff), np.cos(diff))
        return np.sqrt(np.mean(diff**2, axis=0))

    rmse_comp = compute_euler_rmse(comp_history['euler'], true_euler)
    rmse_ekf = compute_euler_rmse(ekf_history['euler'], true_euler)
    rmse_ukf = compute_euler_rmse(ukf_history['euler'], true_euler)

    print("\n  RMSE (Root Mean Square Error):")
    print("  " + "-" * 50)
    print(f"  {'Filter':<20} {'Roll':<12} {'Pitch':<12} {'Yaw':<12}")
    print("  " + "-" * 50)
    print(f"  {'Complementary':<20} {np.rad2deg(rmse_comp[0]):>8.3f}°   {np.rad2deg(rmse_comp[1]):>8.3f}°   {np.rad2deg(rmse_comp[2]):>8.3f}°")
    print(f"  {'EKF':<20} {np.rad2deg(rmse_ekf[0]):>8.3f}°   {np.rad2deg(rmse_ekf[1]):>8.3f}°   {np.rad2deg(rmse_ekf[2]):>8.3f}°")
    print(f"  {'UKF':<20} {np.rad2deg(rmse_ukf[0]):>8.3f}°   {np.rad2deg(rmse_ukf[1]):>8.3f}°   {np.rad2deg(rmse_ukf[2]):>8.3f}°")
    print("  " + "-" * 50)
    print()

    # ========== VISUALIZATION ==========
    print("Generating visualizations...")

    # 1. Filter Comparison
    fig1 = plot_filter_comparison(
        time, true_euler,
        comp_history['euler'],
        ekf_history['euler'],
        ukf_history['euler']
    )
    fig1.savefig('filter_comparison.png', dpi=150, bbox_inches='tight')
    print("  ✓ Filter comparison plot saved")

    # 2. RMSE Comparison
    rmse_dict = {
        'Complementary': np.rad2deg(rmse_comp),
        'EKF': np.rad2deg(rmse_ekf),
        'UKF': np.rad2deg(rmse_ukf)
    }
    fig2 = plot_rmse_comparison(rmse_dict)
    fig2.savefig('rmse_comparison.png', dpi=150, bbox_inches='tight')
    print("  ✓ RMSE comparison plot saved")

    # 3. Sensor Data
    fig3 = plot_sensor_data(
        time,
        imu_history['accel'],
        imu_history['gyro'],
        imu_history['mag']
    )
    fig3.savefig('sensor_data.png', dpi=150, bbox_inches='tight')
    print("  ✓ Sensor data plot saved")

    # 4. Bias Drift
    fig4 = plot_bias_drift(
        time,
        imu_history['gyro_bias'],
        ekf_history['bias'],
        title="Gyroscope Bias (True vs. EKF Estimate)"
    )
    fig4.savefig('bias_drift.png', dpi=150, bbox_inches='tight')
    print("  ✓ Bias drift plot saved")

    # 5. Covariance Trace (EKF)
    fig5 = plot_covariance_trace(
        ekf_history['time'],
        ekf_history['P_trace'],
        title="EKF Covariance Trace"
    )
    fig5.savefig('covariance_ekf.png', dpi=150, bbox_inches='tight')
    print("  ✓ EKF covariance plot saved")

    # 6. Covariance Trace (UKF)
    fig6 = plot_covariance_trace(
        ukf_history['time'],
        ukf_history['P_trace'],
        title="UKF Covariance Trace"
    )
    fig6.savefig('covariance_ukf.png', dpi=150, bbox_inches='tight')
    print("  ✓ UKF covariance plot saved")

    print()
    print("=" * 70)
    print("SIMULATION COMPLETE")
    print("=" * 70)
    print()
    print("Summary:")
    print(f"  Total samples: {num_steps}")
    print(f"  Simulation time: {duration} s")
    print(f"  Filters tested: 3 (Complementary, EKF, UKF)")
    print()
    print("Output files:")
    print("  - filter_comparison.png")
    print("  - rmse_comparison.png")
    print("  - sensor_data.png")
    print("  - bias_drift.png")
    print("  - covariance_ekf.png")
    print("  - covariance_ukf.png")
    print()
    print("To view plots interactively, uncomment plt.show() at the end of the script.")
    print()

    # Optionally show plots
    # plt.show()


if __name__ == '__main__':
    main()
