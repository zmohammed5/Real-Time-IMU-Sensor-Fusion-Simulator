# Filter Design and Implementation

This document describes the three attitude estimation filters implemented in this simulator.

## Table of Contents

1. [Complementary Filter](#complementary-filter)
2. [Extended Kalman Filter (EKF)](#extended-kalman-filter-ekf)
3. [Unscented Kalman Filter (UKF)](#unscented-kalman-filter-ukf)
4. [Performance Comparison](#performance-comparison)

---

## Complementary Filter

### Overview

The complementary filter is a simple, computationally efficient method for fusing gyroscope and accelerometer/magnetometer data.

### Principle

The filter exploits complementary characteristics:
- **Gyroscope:** Good short-term accuracy, drifts long-term
- **Accelerometer/Magnetometer:** Noisy short-term, stable long-term

### Algorithm

```
q_pred = integrate(q_prev, ω_gyro, dt)     // High-pass (gyro)
q_corr = estimate_from_accel_mag(a, m)     // Low-pass (accel/mag)

q_fused = SLERP(q_pred, q_corr, 1-α)      // Weighted combination
```

where:
- `α` is the trust factor (typically 0.95-0.99)
- `SLERP` is spherical linear interpolation
- High `α` → trust gyro more (responsive but may drift)
- Low `α` → trust accel/mag more (stable but noisy)

### Implementation Details

**1. Gyroscope Integration:**
```python
q_dot = 0.5 * Ω(ω) * q
q_new = q + q_dot * dt
q_new = normalize(q_new)
```

**2. Accelerometer/Magnetometer Correction:**

Using TRIAD algorithm to compute orientation from two vector observations:

```python
# Measured directions in body frame
down = accel / ||accel||
north_component = mag / ||mag||

# Build orthonormal frame
east = cross(down, north_component)
east = east / ||east||
north = cross(east, down)

# Rotation matrix (body to world)
R = [north, east, down]
q_corr = quaternion_from_rotation_matrix(R)
```

**3. Fusion:**
```python
q_fused = SLERP(q_gyro, q_accel_mag, 1-α)
```

### Tuning Parameters

| Parameter | Range | Effect |
|-----------|-------|--------|
| α | 0.95-0.99 | Higher = more responsive, more drift |
| α | 0.90-0.95 | Lower = more stable, more noise |

### Advantages

- ✅ Simple implementation
- ✅ Low computational cost
- ✅ No matrix operations required
- ✅ Intuitive tuning (single parameter)

### Limitations

- ❌ No bias estimation
- ❌ Fixed weighting (not adaptive)
- ❌ Sensitive to linear accelerations
- ❌ No uncertainty quantification

---

## Extended Kalman Filter (EKF)

### Overview

The EKF applies Kalman filtering to nonlinear systems by linearizing around the current state estimate.

### State Vector

```
x = [q₀, q₁, q₂, q₃, bₓ, bᵧ, bᵤ]ᵀ
```

where:
- `q` = orientation quaternion (4 elements)
- `b` = gyroscope bias (3 elements)

Total state dimension: **n = 7**

### Process Model

**Continuous-time dynamics:**
```
dq/dt = (1/2) Ω(ω - b) q
db/dt = 0   (random walk)
```

**Discrete-time propagation:**
```
q(k+1) = q(k) + (1/2) Ω(ω(k) - b(k)) q(k) · dt
b(k+1) = b(k)
```

### Measurement Model

**Accelerometer:**
```
z_acc = R(q)^T · g + n_acc
```

where:
- `g = [0, 0, -9.81]ᵀ` is gravity in world frame
- `n_acc ~ N(0, R_acc)` is measurement noise

**Magnetometer:**
```
z_mag = R(q)^T · m + n_mag
```

where:
- `m` is magnetic field in world frame
- `n_mag ~ N(0, R_mag)` is measurement noise

### EKF Algorithm

**Prediction Step:**

1. State propagation:
```
x̂(k|k-1) = f(x̂(k-1|k-1), u(k))
```

2. Compute state transition Jacobian:
```
F = ∂f/∂x |_{x̂(k-1|k-1)}
```

3. Covariance prediction:
```
P(k|k-1) = F · P(k-1|k-1) · F^T + Q
```

**Update Step:**

1. Measurement prediction:
```
ẑ = h(x̂(k|k-1))
```

2. Compute measurement Jacobian:
```
H = ∂h/∂x |_{x̂(k|k-1)}
```

3. Innovation:
```
y = z - ẑ
```

4. Innovation covariance:
```
S = H · P(k|k-1) · H^T + R
```

5. Kalman gain:
```
K = P(k|k-1) · H^T · S^(-1)
```

6. State update:
```
x̂(k|k) = x̂(k|k-1) + K · y
```

7. Covariance update:
```
P(k|k) = (I - K·H) · P(k|k-1)
```

### Jacobian Computation

**State Transition Jacobian (F):**

```
F = I + [∂q̇/∂q    ∂q̇/∂b] · dt
        [   0         0   ]

where:
∂q̇/∂q = (1/2) Ω(ω - b)

∂q̇/∂b = -(1/2) Ξ(q)

Ξ(q) = [−q₁  −q₂  −q₃]
       [ q₀  −q₃   q₂]
       [ q₃   q₀  −q₁]
       [−q₂   q₁   q₀]
```

**Measurement Jacobian (H) for accelerometer:**

```
H = [∂h_acc/∂q    0]
```

The partial derivative `∂h_acc/∂q` is computed analytically from:
```
h_acc(q) = R(q)^T · g
```

This results in a 3×4 matrix with elements:
```
H[i,j] = 2 * (derivative of rotation matrix element w.r.t. quaternion component)
```

### Noise Covariance Tuning

**Process noise (Q):**
```
Q = diag([σ_q², σ_q², σ_q², σ_q², σ_b², σ_b², σ_b²])
```

Typical values:
- `σ_q = 1e-4` rad/s (quaternion process noise)
- `σ_b = 1e-6` rad/s² (bias drift)

**Measurement noise (R):**
```
R_acc = σ_acc² · I₃    (accelerometer)
R_mag = σ_mag² · I₃    (magnetometer)
```

Typical values:
- `σ_acc = 0.1` m/s²
- `σ_mag = 1.0` μT

### Advantages

- ✅ Optimal for linear systems
- ✅ Bias estimation
- ✅ Uncertainty quantification (covariance)
- ✅ Well-established theory

### Limitations

- ❌ Requires Jacobian computation
- ❌ Linearization errors for highly nonlinear systems
- ❌ Sensitive to tuning
- ❌ May diverge if linearization is poor

---

## Unscented Kalman Filter (UKF)

### Overview

The UKF uses the **Unscented Transform** to handle nonlinearity without computing Jacobians. It propagates a minimal set of carefully chosen **sigma points** through the nonlinear functions.

### State Vector

Same as EKF:
```
x = [q₀, q₁, q₂, q₃, bₓ, bᵧ, bᵤ]ᵀ
```

Dimension: **n = 7**

### Sigma Points

**Generation:**

For state `x` with covariance `P`:
```
χ₀ = x
χᵢ = x + (√((n+λ)P))ᵢ      for i = 1,...,n
χᵢ₊ₙ = x - (√((n+λ)P))ᵢ    for i = 1,...,n
```

Total sigma points: **2n + 1 = 15**

where:
- `λ = α²(n + κ) - n` is scaling parameter
- `α` controls spread (typically 0.001)
- `κ` is secondary scaling (typically 0)

**Weights:**

Mean weights:
```
W₀^(m) = λ / (n + λ)
Wᵢ^(m) = 1 / (2(n + λ))    for i = 1,...,2n
```

Covariance weights:
```
W₀^(c) = λ / (n + λ) + (1 - α² + β)
Wᵢ^(c) = 1 / (2(n + λ))    for i = 1,...,2n
```

where `β = 2` for Gaussian distributions.

### UKF Algorithm

**Prediction Step:**

1. Generate sigma points:
```
χ(k-1|k-1) = sigma_points(x̂(k-1|k-1), P(k-1|k-1))
```

2. Propagate sigma points:
```
χ(k|k-1)ᵢ = f(χ(k-1|k-1)ᵢ, u(k))    for all i
```

3. Predicted mean:
```
x̂(k|k-1) = Σᵢ Wᵢ^(m) χ(k|k-1)ᵢ
```

4. Predicted covariance:
```
P(k|k-1) = Σᵢ Wᵢ^(c) [χ(k|k-1)ᵢ - x̂(k|k-1)][χ(k|k-1)ᵢ - x̂(k|k-1)]^T + Q
```

**Update Step:**

1. Transform sigma points through measurement model:
```
Zᵢ = h(χ(k|k-1)ᵢ)    for all i
```

2. Predicted measurement:
```
ẑ(k|k-1) = Σᵢ Wᵢ^(m) Zᵢ
```

3. Innovation covariance:
```
Pᵧᵧ = Σᵢ Wᵢ^(c) [Zᵢ - ẑ][Zᵢ - ẑ]^T + R
```

4. Cross-covariance:
```
Pₓᵧ = Σᵢ Wᵢ^(c) [χ(k|k-1)ᵢ - x̂][Zᵢ - ẑ]^T
```

5. Kalman gain:
```
K = Pₓᵧ · Pᵧᵧ^(-1)
```

6. State update:
```
x̂(k|k) = x̂(k|k-1) + K · [z - ẑ]
```

7. Covariance update:
```
P(k|k) = P(k|k-1) - K · Pᵧᵧ · K^T
```

### Quaternion Handling

**Normalization:**

After each propagation and update, renormalize quaternion:
```
q ← q / ||q||
```

**Difference computation:**

When computing sigma point differences, handle quaternion double-cover:
```
if dot(qᵢ, q̄) < 0:
    qᵢ ← -qᵢ    # Ensure shortest path

Δq = qᵢ - q̄
```

### UKF Parameters

| Parameter | Symbol | Typical Value | Effect |
|-----------|--------|---------------|--------|
| Alpha | α | 0.001 | Sigma point spread |
| Beta | β | 2 | Prior knowledge (2 for Gaussian) |
| Kappa | κ | 0 | Secondary scaling |

### Advantages

- ✅ No Jacobian computation required
- ✅ Better handling of nonlinearity
- ✅ Bias estimation
- ✅ Uncertainty quantification
- ✅ More accurate covariance propagation

### Limitations

- ❌ Higher computational cost (2n+1 sigma points)
- ❌ More parameters to tune
- ❌ Requires careful quaternion handling

---

## Performance Comparison

### Computational Complexity

| Filter | Multiplications per update | Matrix inversions |
|--------|---------------------------|-------------------|
| Complementary | O(1) | 0 |
| EKF | O(n²m) | 1 (m×m matrix) |
| UKF | O(n³) | 1 (m×m matrix) |

where:
- n = state dimension (7 for our case)
- m = measurement dimension (3 for accel/mag)

### Accuracy

**Typical RMSE (degrees) for stationary test:**

| Filter | Roll | Pitch | Yaw |
|--------|------|-------|-----|
| Complementary | 0.5-1.0 | 0.5-1.0 | 1.0-2.0 |
| EKF | 0.2-0.5 | 0.2-0.5 | 0.5-1.0 |
| UKF | 0.1-0.3 | 0.1-0.3 | 0.3-0.8 |

*Note: Actual performance depends on tuning and motion profile.*

### Convergence Speed

| Filter | Time to converge | Overshoot |
|--------|------------------|-----------|
| Complementary | Fast (1-2 s) | Moderate |
| EKF | Medium (2-5 s) | Low |
| UKF | Medium (2-5 s) | Very Low |

### Robustness

**Linear acceleration:**
- Complementary: ⚠️ Sensitive (no compensation)
- EKF: ✅ Moderate (covariance-based)
- UKF: ✅ Good (better nonlinearity handling)

**High angular rates:**
- Complementary: ⚠️ May diverge
- EKF: ⚠️ Linearization errors
- UKF: ✅ Robust

**Sensor noise:**
- Complementary: ⚠️ Fixed weighting
- EKF: ✅ Adaptive (Kalman gain)
- UKF: ✅ Adaptive (Kalman gain)

### Recommendations

**Use Complementary Filter when:**
- Computational resources are limited
- Simple, fast solution needed
- Motion is relatively smooth
- Bias estimation not critical

**Use EKF when:**
- Moderate computational resources available
- Bias estimation required
- Uncertainty quantification needed
- System is not highly nonlinear

**Use UKF when:**
- Computational resources available
- Best accuracy required
- Severe nonlinearities present
- Robust performance critical

---

## Filter Tuning Guidelines

### Complementary Filter

1. Start with α = 0.98
2. Increase α if response is too sluggish
3. Decrease α if estimate is too noisy
4. Watch for drift at high α values

### EKF/UKF

1. **Process noise (Q):**
   - Increase if filter lags behind true state
   - Decrease if estimate is too noisy

2. **Measurement noise (R):**
   - Should match actual sensor characteristics
   - Increase if measurements are unreliable
   - Decrease if sensors are very accurate

3. **Initial covariance (P₀):**
   - Large values → slow convergence but safe
   - Small values → fast convergence but may diverge

4. **Validation:**
   - Monitor innovation sequences (should be zero-mean)
   - Check covariance consistency
   - Verify filter doesn't diverge

---

## References

1. Mahony, R., Hamel, T., & Pflimlin, J. M. (2008). *Nonlinear complementary filters on the special orthogonal group*. IEEE TAC.
2. Julier, S. J., & Uhlmann, J. K. (2004). *Unscented filtering and nonlinear estimation*. Proceedings of the IEEE.
3. Kraft, E. (2003). *A quaternion-based unscented Kalman filter for orientation tracking*. IEEE ICIS.
4. Sabatini, A. M. (2006). *Quaternion-based extended Kalman filter for determining orientation by inertial and magnetic sensing*. IEEE TBME.
