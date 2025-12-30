#!/usr/bin/env python3
"""
Main Entry Point for Sensor Fusion Simulator

This script provides a command-line interface to run the complete
sensor fusion simulation with all three filters.
"""

import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for interactive plots
import matplotlib.pyplot as plt

from sim import (
    MotionSimulator,
    SinusoidalMotion,
    CircularMotion,
    StationaryMotion,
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
    plot_filter_comparison,
    plot_sensor_data,
    plot_rmse_comparison,
    compute_rmse
)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Real-Time Sensor Fusion Simulator (IMU + EKF + UKF)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                           # Run with default parameters
  %(prog)s --duration 60             # Run for 60 seconds
  %(prog)s --motion circular         # Use circular motion
  %(prog)s --no-plot                 # Don't show plots
  %(prog)s --filter ekf              # Run only EKF
        """
    )

    parser.add_argument(
        '--duration', '-d',
        type=float,
        default=30.0,
        help='Simulation duration in seconds (default: 30.0)'
    )

    parser.add_argument(
        '--sample-rate', '-r',
        type=float,
        default=100.0,
        help='IMU sample rate in Hz (default: 100.0)'
    )

    parser.add_argument(
        '--motion', '-m',
        choices=['sinusoidal', 'circular', 'stationary'],
        default='sinusoidal',
        help='Motion profile type (default: sinusoidal)'
    )

    parser.add_argument(
        '--filter', '-f',
        choices=['all', 'complementary', 'ekf', 'ukf'],
        default='all',
        help='Which filter(s) to run (default: all)'
    )

    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='Do not display plots'
    )

    parser.add_argument(
        '--save-plots',
        action='store_true',
        help='Save plots to files'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )

    return parser.parse_args()


def create_motion_profile(motion_type):
    """Create motion profile based on type."""
    if motion_type == 'sinusoidal':
        return SinusoidalMotion(
            amplitude=np.array([1.0, 1.0, 0.5]),
            frequency=np.array([0.1, 0.15, 0.2]),
            angular_amplitude=np.array([0.3, 0.3, 0.2]),
            angular_frequency=np.array([0.2, 0.25, 0.3])
        )
    elif motion_type == 'circular':
        return CircularMotion(radius=5.0, angular_rate=0.2)
    elif motion_type == 'stationary':
        return StationaryMotion()
    else:
        raise ValueError(f"Unknown motion type: {motion_type}")


def main():
    """Main simulation function."""

    # Parse arguments
    args = parse_args()

    print("=" * 70)
    print("REAL-TIME SENSOR FUSION SIMULATOR")
    print("=" * 70)
    print()
    print("Configuration:")
    print(f"  Duration: {args.duration} s")
    print(f"  Sample Rate: {args.sample_rate} Hz")
    print(f"  Motion Profile: {args.motion}")
    print(f"  Filters: {args.filter}")
    print(f"  Random Seed: {args.seed}")
    print()

    # Setup simulation
    dt = 1.0 / args.sample_rate

    # Create motion simulator
    print("Initializing motion simulator...")
    initial_state = RigidBody(
        orientation=Quaternion.from_euler(0.0, 0.0, 0.0)
    )
    motion_profile = create_motion_profile(args.motion)
    motion_sim = MotionSimulator(initial_state=initial_state, motion_profile=motion_profile)
    print("  ✓ Motion simulator ready")

    # Create IMU
    print("Initializing IMU sensor...")
    config = {'sample_rate': args.sample_rate}
    imu = IMUSensor(motion_sim, seed=args.seed, config=config)
    print("  ✓ IMU sensor ready")

    # Create filters
    print("Initializing filters...")
    filters = {}

    if args.filter in ['all', 'complementary']:
        filters['Complementary'] = ComplementaryFilter(alpha=0.98, use_magnetometer=True)
        print("  ✓ Complementary Filter")

    if args.filter in ['all', 'ekf']:
        filters['EKF'] = ExtendedKalmanFilter(
            process_noise={'gyro': 1e-4, 'bias': 1e-6},
            measurement_noise={'accel': 0.1, 'mag': 1.0}
        )
        print("  ✓ Extended Kalman Filter")

    if args.filter in ['all', 'ukf']:
        filters['UKF'] = UnscentedKalmanFilter(
            process_noise={'gyro': 1e-4, 'bias': 1e-6},
            measurement_noise={'accel': 0.1, 'mag': 1.0}
        )
        print("  ✓ Unscented Kalman Filter")

    print()

    # Run simulation
    print("Running simulation...")
    num_steps = int(args.duration * args.sample_rate)
    progress_interval = max(1, num_steps // 20)

    for i in range(num_steps):
        if i % progress_interval == 0:
            progress = (i / num_steps) * 100
            bar_length = 40
            filled = int(bar_length * i / num_steps)
            bar = '█' * filled + '-' * (bar_length - filled)
            print(f'\r  [{bar}] {progress:.1f}%', end='', flush=True)

        # Update IMU
        measurements = imu.update()
        gyro = measurements['gyroscope']
        accel = measurements['accelerometer']
        mag = measurements['magnetometer']

        # Update filters
        for filter_obj in filters.values():
            filter_obj.update(gyro, accel, mag, dt)

    print('\r  [' + '█' * 40 + '] 100.0%')
    print("  ✓ Simulation complete")
    print()

    # Extract data
    print("Processing results...")
    imu_history = imu.get_history_arrays()
    time = imu_history['time']

    # True orientation
    motion_history = motion_sim.get_history()
    true_euler = np.array([state.orientation.to_euler() for _, state in motion_history])

    # Filter results
    filter_histories = {name: f.get_history() for name, f in filters.items()}

    # Compute RMSE
    print("\nPerformance Metrics (RMSE):")
    print("  " + "-" * 55)
    print(f"  {'Filter':<20} {'Roll':<12} {'Pitch':<12} {'Yaw':<12}")
    print("  " + "-" * 55)

    rmse_results = {}
    for name, history in filter_histories.items():
        diff = history['euler'] - true_euler
        diff = np.arctan2(np.sin(diff), np.cos(diff))
        rmse = np.sqrt(np.mean(diff**2, axis=0))
        rmse_results[name] = np.rad2deg(rmse)

        print(f"  {name:<20} {rmse_results[name][0]:>8.3f}°   "
              f"{rmse_results[name][1]:>8.3f}°   {rmse_results[name][2]:>8.3f}°")

    print("  " + "-" * 55)
    print()

    # Visualization
    if not args.no_plot or args.save_plots:
        print("Generating visualizations...")

        if len(filters) >= 3:
            # Full comparison
            fig = plot_filter_comparison(
                time, true_euler,
                filter_histories['Complementary']['euler'],
                filter_histories['EKF']['euler'],
                filter_histories['UKF']['euler']
            )
        else:
            # Single or partial comparison
            fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
            labels = ['Roll', 'Pitch', 'Yaw']

            for i, (ax, label) in enumerate(zip(axes, labels)):
                ax.plot(time, np.rad2deg(true_euler[:, i]), 'k-', label='True', linewidth=2)

                for name, history in filter_histories.items():
                    ax.plot(time, np.rad2deg(history['euler'][:, i]), label=name, linewidth=1.5)

                ax.set_ylabel(f'{label} (deg)')
                ax.grid(True, alpha=0.3)
                ax.legend()

            axes[-1].set_xlabel('Time (s)')
            fig.suptitle('Attitude Estimation')
            plt.tight_layout()

        if args.save_plots:
            fig.savefig('simulation_results.png', dpi=150, bbox_inches='tight')
            print("  ✓ Saved: simulation_results.png")

        if not args.no_plot:
            print("  ✓ Displaying plots...")
            plt.show()

    print()
    print("=" * 70)
    print("SIMULATION COMPLETE")
    print("=" * 70)
    print()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSimulation interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
