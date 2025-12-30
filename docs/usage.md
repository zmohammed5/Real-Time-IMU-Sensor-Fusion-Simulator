# Usage Guide

This guide shows how to use the sensor fusion simulator.

## Quick Start

```python
from sim import MotionSimulator, SinusoidalMotion, IMUSensor
from filters import ComplementaryFilter, ExtendedKalmanFilter, UnscentedKalmanFilter
import numpy as np

# Create motion simulator
motion_sim = MotionSimulator(motion_profile=SinusoidalMotion())

# Create IMU sensor
imu = IMUSensor(motion_sim, seed=42)

# Create filter
filter = ComplementaryFilter(alpha=0.98)

# Run simulation
for i in range(1000):
    # Update IMU
    measurements = imu.update()

    # Update filter
    orientation = filter.update(
        measurements['gyroscope'],
        measurements['accelerometer'],
        measurements['magnetometer'],
        dt=imu.get_dt()
    )

    # Get Euler angles
    roll, pitch, yaw = orientation.to_euler()
    print(f"Roll: {np.rad2deg(roll):.2f}°, Pitch: {np.rad2deg(pitch):.2f}°, Yaw: {np.rad2deg(yaw):.2f}°")
```

## Detailed Examples

See the `examples/` directory for complete examples:
- `basic_simulation.py` - Basic simulation with visualization
- All functionality demonstrated

## API Reference

### Motion Simulation

```python
from sim import MotionSimulator, RigidBody, Quaternion

# Custom initial state
initial_state = RigidBody(
    position=np.array([0, 0, 0]),
    orientation=Quaternion.from_euler(0.1, 0.2, 0.0),
    angular_velocity=np.array([0.1, 0, 0])
)

motion_sim = MotionSimulator(initial_state=initial_state)
```

### IMU Configuration

```python
from sim import IMUSensor

config = {
    'sample_rate': 100.0  # Hz
}

imu = IMUSensor(motion_sim, seed=42, config=config)
```

### Filter Configuration

```python
# Complementary Filter
comp_filter = ComplementaryFilter(
    alpha=0.98,
    use_magnetometer=True
)

# EKF
process_noise = {'gyro': 1e-4, 'bias': 1e-6}
measurement_noise = {'accel': 0.1, 'mag': 1.0}

ekf = ExtendedKalmanFilter(
    process_noise=process_noise,
    measurement_noise=measurement_noise
)

# UKF
ukf = UnscentedKalmanFilter(
    process_noise=process_noise,
    measurement_noise=measurement_noise,
    alpha=0.001,
    beta=2.0
)
```

### Visualization

```python
from viz import plot_euler_angles, plot_filter_comparison
import matplotlib.pyplot as plt

# Get history
history = filter.get_history()

# Plot Euler angles
fig = plot_euler_angles(
    history['time'],
    history['euler'],
    title="Attitude Estimation"
)
plt.show()
```

## Command Line Interface

Run the main simulation:

```bash
python run.py
```

Run tests:

```bash
python -m pytest tests/
```

## Tips and Best Practices

1. **Choose appropriate sample rate:** 100 Hz is typical for IMU
2. **Tune filters carefully:** Start with default parameters
3. **Monitor convergence:** Check covariance traces for Kalman filters
4. **Handle gimbal lock:** Be aware of singularities at pitch = ±90°
5. **Validate with ground truth:** Compare estimates with true values
