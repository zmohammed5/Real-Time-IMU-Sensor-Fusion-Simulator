# Mathematical Background

This document provides the mathematical foundations for the sensor fusion simulator.

## Table of Contents

1. [Quaternion Mathematics](#quaternion-mathematics)
2. [Rigid Body Kinematics](#rigid-body-kinematics)
3. [IMU Sensor Models](#imu-sensor-models)
4. [Reference Frames](#reference-frames)

---

## Quaternion Mathematics

### Representation

A unit quaternion represents 3D rotation:

```
q = w + xi + yj + zk = [w, x, y, z]ᵀ
```

where:
- `w` is the scalar (real) part
- `x, y, z` are the vector (imaginary) parts
- For unit quaternions: `w² + x² + y² + z² = 1`

### Properties

**Conjugate:**
```
q* = [w, -x, -y, -z]ᵀ
```

**Inverse (for unit quaternions):**
```
q⁻¹ = q*
```

**Multiplication (Hamilton product):**
```
q₁ ⊗ q₂ = [w₁w₂ - x₁x₂ - y₁y₂ - z₁z₂,
           w₁x₂ + x₁w₂ + y₁z₂ - z₁y₂,
           w₁y₂ - x₁z₂ + y₁w₂ + z₁x₂,
           w₁z₂ + x₁y₂ - y₁x₂ + z₁w₂]ᵀ
```

### Rotation Operations

**Rotating a vector v:**
```
v' = q ⊗ [0, v] ⊗ q*
```

**Rotation matrix from quaternion:**
```
R(q) = [1-2(y²+z²)   2(xy-wz)     2(xz+wy)  ]
       [2(xy+wz)     1-2(x²+z²)   2(yz-wx)  ]
       [2(xz-wy)     2(yz+wx)     1-2(x²+y²)]
```

### Conversions

**From Euler angles (ZYX sequence):**
```
cy = cos(yaw/2),   sy = sin(yaw/2)
cp = cos(pitch/2), sp = sin(pitch/2)
cr = cos(roll/2),  sr = sin(roll/2)

w = cr*cp*cy + sr*sp*sy
x = sr*cp*cy - cr*sp*sy
y = cr*sp*cy + sr*cp*sy
z = cr*cp*sy - sr*sp*cy
```

**To Euler angles:**
```
roll  = atan2(2(wy+xz), 1-2(y²+z²))
pitch = asin(2(wy-zx))
yaw   = atan2(2(wz+xy), 1-2(y²+z²))
```

### Quaternion Kinematics

Time derivative of quaternion:
```
dq/dt = (1/2) Ω(ω) q
```

where Ω(ω) is the quaternion rate matrix:
```
Ω(ω) = [  0   -ωₓ  -ωᵧ  -ωᵤ ]
       [ ωₓ    0    ωᵤ  -ωᵧ ]
       [ ωᵧ   -ωᵤ   0    ωₓ ]
       [ ωᵤ    ωᵧ  -ωₓ   0  ]
```

---

## Rigid Body Kinematics

### State Variables

**Position and velocity (world frame):**
```
p = [x, y, z]ᵀ         (position)
v = [vₓ, vᵧ, vᵤ]ᵀ      (velocity)
```

**Orientation and angular velocity:**
```
q = [w, x, y, z]ᵀ      (orientation quaternion)
ω = [ωₓ, ωᵧ, ωᵤ]ᵀ      (angular velocity, body frame)
```

### Equations of Motion

**Translational dynamics:**
```
dp/dt = v
dv/dt = a   (acceleration in world frame)
```

**Rotational dynamics:**
```
dq/dt = (1/2) Ω(ω) q
dω/dt = α   (angular acceleration, body frame)
```

### Integration

Using RK4 (Runge-Kutta 4th order) for numerical integration:

```
k₁ = f(tₙ, yₙ)
k₂ = f(tₙ + dt/2, yₙ + dt*k₁/2)
k₃ = f(tₙ + dt/2, yₙ + dt*k₂/2)
k₄ = f(tₙ + dt, yₙ + dt*k₃)

yₙ₊₁ = yₙ + (dt/6)(k₁ + 2k₂ + 2k₃ + k₄)
```

After integration, quaternion must be renormalized:
```
q ← q / ||q||
```

---

## IMU Sensor Models

### Accelerometer

**Ideal model:**
```
aₘₑₐₛ = R^T(a_world - g)
```

where:
- `R` is the rotation matrix from body to world frame
- `a_world` is linear acceleration in world frame
- `g` is gravity vector (typically `[0, 0, -9.81]ᵀ` m/s²)

**Real-world model with errors:**
```
aₘₑₐₛ = M·S·(R^T(a_world - g) + b + n)
```

where:
- `M` is misalignment matrix
- `S` is scale factor matrix (diagonal)
- `b` is bias vector
- `n` is white noise: `n ~ N(0, σₐ²I)`

**Bias model (Gauss-Markov process):**
```
db/dt = -b/τ + w(t)
```

where:
- `τ` is correlation time
- `w(t)` is white noise with intensity `σ_b²`

Discrete-time update:
```
b(k+1) = b(k)·exp(-dt/τ) + w_d
w_d ~ N(0, σ_b²·dt)
```

### Gyroscope

**Ideal model:**
```
ωₘₑₐₛ = ω_true
```

**Real-world model:**
```
ωₘₑₐₛ = M·S·(ω_true + b + n)
```

where components are similar to accelerometer.

**Typical specifications (MEMS):**
- Noise density: 0.01 °/s/√Hz
- Bias instability: 10 °/h
- Scale factor error: 50-100 ppm

### Magnetometer

**Ideal model:**
```
mₘₑₐₛ = R^T·m_world
```

where `m_world` is the Earth's magnetic field in world frame.

**Real-world model:**
```
mₘₑₐₛ = M·S·(R^T·m_world + b + n)
```

**Earth's magnetic field:**
- Typical values: 25-65 μT
- Has both horizontal (north) and vertical (inclination) components
- Varies by location

---

## Reference Frames

### World Frame (NED - North-East-Down)

- **X-axis:** Points north
- **Y-axis:** Points east
- **Z-axis:** Points down (towards Earth's center)

### Body Frame

- **X-axis:** Points forward (roll axis)
- **Y-axis:** Points right (pitch axis)
- **Z-axis:** Points down (yaw axis)

### Transformations

**World to body:**
```
v_body = R^T(q) · v_world
```

**Body to world:**
```
v_world = R(q) · v_body
```

where `R(q)` is the rotation matrix computed from quaternion `q`.

---

## Continuous vs. Discrete Time

### Continuous-time models

Used for theoretical analysis and derivation:
```
ẋ = f(x, u, t)
y = h(x, t)
```

### Discrete-time models

Used for implementation:
```
x(k+1) = f_d(x(k), u(k), k)
y(k) = h_d(x(k), k)
```

### Discretization

First-order (Euler):
```
x(k+1) = x(k) + f(x(k), u(k)) · dt
```

Fourth-order (RK4):
More accurate, see integration section above.

---

## Noise Models

### White Noise

Gaussian white noise:
```
n ~ N(0, σ²)
```

Characterized by:
- Zero mean: E[n] = 0
- Variance: E[n²] = σ²
- Uncorrelated in time: E[n(t₁)n(t₂)] = 0 for t₁ ≠ t₂

### Colored Noise (Gauss-Markov)

First-order Gauss-Markov:
```
dn/dt = -n/τ + w(t)
```

where:
- `τ` is correlation time
- `w(t)` is white noise driving term

### Random Walk

Integration of white noise:
```
dx/dt = w(t)
```

Variance grows linearly with time:
```
σ²(t) = σ_w² · t
```

---

## References

1. Kuipers, J. B. (1999). *Quaternions and Rotation Sequences*. Princeton University Press.
2. Trawny, N., & Roumeliotis, S. I. (2005). *Indirect Kalman Filter for 3D Attitude Estimation*. Technical Report.
3. Sola, J. (2017). *Quaternion kinematics for the error-state Kalman filter*. arXiv preprint.
4. Woodman, O. J. (2007). *An introduction to inertial navigation*. University of Cambridge Technical Report.
