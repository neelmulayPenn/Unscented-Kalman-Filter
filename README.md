# Unscented Kalman Filter for Quadrotor state estimation

This project implements a quaternion-based Unscented Kalman Filter (UKF) for 3D attitude estimation (roll, pitch, yaw) using IMU accelerometer and gyroscope data, with Vicon used as ground truth for validation and sensor calibration.

The implementation emphasizes practical sensor calibration and robust state estimation details that are directly relevant to robotics perception and sensor-calibration roles.

---

## Problem Statement

Given IMU streams:
- Accelerometer: body-frame specific force (dominated by gravity in low dynamic motion)
- Gyroscope: angular velocity in raw sensor axis order

Estimate orientation over time while handling:
- Nonlinear attitude kinematics
- Quaternion manifold constraints
- Sensor bias and noise
- Partial observability (yaw is weakly observable from gravity-only acceleration)

---


## Repository Structure

- `ukf.py`: Main estimator and evaluation script
- `quaternion.py`: Quaternion math utilities (multiplication, inverse, axis-angle, Euler)
- `bias.py`: Offline IMU bias estimation from Vicon reference
- `data_loader.py`: Diagnostic script for signal/frame checks and preliminary bias inspection
- `estimate_rot.py`, `test.py`: Earlier/alternate UKF and calibration experiments
- `imu/*.npy`: IMU datasets
- `vicon/*.npy`: Vicon ground truth datasets
---

## State, Process, and Measurement Models

### State Representation

The filter state is 6D in minimal coordinates:

$$
\mathbf{x}_k = \begin{bmatrix}
\delta\boldsymbol{\theta}_k \\
\boldsymbol{\omega}_k
\end{bmatrix}
\in \mathbb{R}^6
$$

- $\delta\boldsymbol{\theta}$: local tangent-space attitude error (3D axis-angle perturbation)
- $\boldsymbol{\omega}$: angular velocity (3D)

Global mean attitude is carried as a quaternion $q_k$.

### Process Model

Quaternion propagation:

$$
q_{k+1} = q_k \otimes \Delta q(\boldsymbol{\omega}_k, \Delta t)
$$

with:

$$
\Delta q = \exp\left(\frac{1}{2}\boldsymbol{\omega}\Delta t\right)
$$

Angular velocity is modeled as random walk / piecewise constant over one step:

$$
\boldsymbol{\omega}_{k+1} \approx \boldsymbol{\omega}_k
$$

### Measurement Model

Predicted sensor outputs from each sigma point:

$$
\hat{\mathbf{y}} = \begin{bmatrix}
\hat{\mathbf{a}} \\
\hat{\boldsymbol{\omega}}
\end{bmatrix}
= \begin{bmatrix}
R(q)^T\mathbf{g} \\
\boldsymbol{\omega}
\end{bmatrix}
$$

- Gravity is rotated into body frame using quaternion sandwich product.
- Gyro measurement is directly the angular-rate state.

---


## UKF: Code-to-Algorithm Mapping

This section maps the UKF math to exact implementation blocks.

### 1) Sigma-point generation in tangent space

Implemented in `make_sigma_points` in `ukf.py`.

What it does:
- Computes matrix square root of covariance `cov`.
- Builds symmetric sigma perturbations $\pm\sqrt{nP}_{(:,i)}$.
- Interprets first 3 dimensions as axis-angle rotation perturbation and next 3 as angular-rate perturbation.
- Lifts attitude perturbation to quaternion and composes with mean quaternion.

### 2) Process propagation of each sigma point

Implemented in `process_model` and the propagation loop inside `estimate_rot` in `ukf.py`.

What it does:
- Reorders gyro raw convention `[Wz, Wx, Wy]` into `[Wx, Wy, Wz]` for axis-angle integration.
- Converts incremental rotation to `q_delta` and propagates with quaternion multiplication.
- Keeps angular velocity as propagated rate state.

### 3) Quaternion mean recovery on manifold

Implemented by the iterative `q_bar` loop inside `estimate_rot` in `ukf.py`.

What it does:
- Computes multiplicative attitude errors for all propagated sigma quaternions.
- Averages axis-angle errors in tangent space.
- Updates quaternion mean iteratively until residual mean error norm is below threshold.

Why it matters:
- Avoids invalid Euclidean averaging of quaternions.
- Preserves manifold consistency and improves stability under nonlinear rotations.

### 4) Predicted covariance in minimal coordinates

Implemented in covariance accumulation block producing `cov_pred` in `ukf.py`.

What it does:
- Builds state residuals `dx = [attitude_error, angular_rate_error]`.
- Forms empirical covariance from sigma residual outer products.

### 5) Measurement sigma points and predicted measurements

Implemented in measurement block of `estimate_rot` in `ukf.py` (`Z_sigma`, `y_hat`, `Sigma_yy`, `Sigma_xy`).

What it does:
- Regenerates sigma points from predicted mean/covariance.
- Predicts accelerometer and gyro measurement for each sigma point.
- Computes predicted measurement mean and innovation covariance.
- Computes state-measurement cross covariance.

### 6) Kalman update on manifold

Implemented in update block (`K`, `delta`, `dq`, `mu_q`, `mu_w`) in `ukf.py`.

What it does:
- Computes Kalman gain from `Sigma_xy` and `Sigma_yy`.
- Applies innovation correction in tangent space.
- Lifts rotational correction to quaternion `dq` and left-multiplies predicted mean quaternion.
- Updates angular-rate state and covariance.

### 7) Numerical robustness

Implemented in covariance post-processing in `ukf.py`.

What it does:
- Enforces covariance symmetry.
- Adds small diagonal jitter (`1e-6 * I`) for positive definiteness and conditioning.

---


## Sensor Debiasing and Calibration Pipeline

This project uses practical, reference-driven bias estimation.

## 1) Offline bias estimation (`bias.py`)

### Accelerometer bias estimation

- Vicon orientation `R(t)` is used to compute expected gravity in body frame:

$$
\mathbf{a}_{true}(t) = R(t)^T\mathbf{g},\quad \mathbf{g}=[0,0,9.81]^T
$$

- Bias samples are computed as measured minus expected gravity under matched timestamps.
- Bias is averaged over selected low-motion samples.

### Gyroscope bias estimation

- Angular velocity reference is recovered from Vicon rotation trajectories:

$$
\dot{R}(t) \approx \frac{R(t+1)-R(t-1)}{t_{k+1}-t_{k-1}},\quad
\Omega = R^T\dot{R}
$$

- Angular rate is extracted from skew-symmetric `Omega`.
- IMU gyroscope raw order is `[Wz, Wx, Wy]`; it is reordered to `[Wx, Wy, Wz]` before comparison.
- Bias is computed as mean residual between IMU rate and Vicon-derived rate.

### Low-motion masking strategy

To reduce contamination from dynamic acceleration and high-rate maneuvers:
- Gyro mask: `||omega_vicon|| < 0.05`
- Accel mask: low angular rate plus `| ||a_meas|| - 9.81 | < 0.75`
- Fallback masks are applied when strict masks are empty.

### Aggregation

Biases are estimated per dataset and then averaged across available sequences.

## 2) Debiasing in runtime UKF (`ukf.py`)

Inside `estimate_rot` in `ukf.py`:
- `gyro_meas = gyro - gyro_bias`
- `accel_meas = accel - accel_bias`

These debiased measurements are fed to the UKF as observations.

## 3) IMU scale/offset calibration experiments (`test.py`)

`test.py` contains an additional calibration model:

$$
\mathbf{y}_{cal} = \mathbf{m}\odot\mathbf{y}_{raw} + \mathbf{c}
$$

where calibration constants are represented through `alpha`, `beta`, and converted to linear scale/offset terms.

This demonstrates a full calibration mindset beyond bias-only correction:
- Sensor model parameterization
- Fixed-parameter calibration deployment
- Comparison with reference trajectories

## Noise Design and Observability Notes

- Process noise `R` and measurement noise `Q` are explicitly tuned in `ukf.py`.
- The accelerometer `z` measurement noise is strongly inflated (`1e6` on one axis term) to reduce spurious coupling into unobservable yaw dynamics when gravity-only information is insufficient.
- Gyroscope carries short-term yaw dynamics; accelerometer primarily stabilizes roll/pitch.

## Quaternion Conventions and Frame Handling

Key convention handling is explicit in code:
- Gyro raw axis order is treated as `[Wz, Wx, Wy]`.
- Process propagation reorders to `[Wx, Wy, Wz]` before axis-angle update.
- Quaternion composition and inverse operations are performed in `quaternion.py`.

This convention bookkeeping is critical for avoiding axis-swapped drift and sign inconsistencies.

---

## Annotated Code Snippets

The sections below include direct excerpts from the implementation. This is intentionally detailed so a reviewer can connect UKF theory to concrete engineering decisions.

### 1) Tangent-space sigma-point construction and manifold lift

This block shows how covariance is converted to symmetric perturbations, then mapped to quaternion + angular-rate sigma points.

```python
def make_sigma_points(mu_q, mu_w, cov):
	n = cov.shape[0] # will be 6
	sqrt = scipy.linalg.sqrtm(cov) #(6,6)
	Xi = np.zeros((2*n,n)) # (12,6)

	for i in range(n):
		val = np.sqrt(n) * sqrt[:,i] # val is thus a (6,)
		Xi[2*i] = val
		Xi[2*i + 1] = -val

	sig_q = []
	sig_w = np.zeros((2*n, 3))

	for i in range(2*n):
		x_3_vector = Xi[i, 0:3] # attitude perturbation
		x_omega = Xi[i, 3:6]    # angular-rate perturbation

		x3_quaternion = Quaternion()
		x3_quaternion.from_axis_angle(x_3_vector)

		qk = x3_quaternion * mu_q
		qk.normalize()

		wk = mu_w + x_omega

		sig_q.append(qk)
		sig_w[i] = wk

	return sig_q, sig_w, Xi
```

Why this matters:
- The filter avoids linearizing attitude directly in Euler space.
- Orientation uncertainty is represented in a local 3D tangent space, then lifted to the quaternion manifold.

### 2) Process model propagation with explicit axis-order handling

This block highlights a critical implementation detail for sensor-calibration and integration correctness: raw gyroscope order `[Wz, Wx, Wy]` is reordered to `[Wx, Wy, Wz]` for axis-angle integration.

```python
def process_model(q, w, dt):
	wz = w[0]
	wx = w[1]
	wy = w[2]

	# convert to xyz order for axis-angle math
	w_xyz = np.array([wx, wy, wz])
	wn = np.linalg.norm(w_xyz)

	if wn < 1e-12:
		q_delta = Quaternion(1, [0, 0, 0])
	else:
		axis_del  = w/wn
		alpha_del = wn * dt
		q_delta = Quaternion()
		q_delta.from_axis_angle(axis_del*alpha_del)

	q_pred = q * q_delta
	q_pred.normalize()
	w_pred = w

	return q_pred, w_pred
```

Why this matters:
- A wrong axis convention here produces physically plausible but incorrect trajectories.
- This is one of the highest-impact details in practical attitude filters.

### 3) Quaternion mean recovery from propagated sigma points

This iterative block computes the quaternion mean on the manifold rather than averaging quaternion components directly.

```python
q_bar = Quaternion(mu_q.scalar(), mu_q.vec().copy())
q_bar.normalize()
E = np.zeros((2*n, 3))
threshold = 1e-5
max_iters = 50
count = 0

while True:
	for i in range(2*n):
		q_err = Y_q[i] * q_bar.inv()
		q_err.normalize()
		E[i] = q_err.axis_angle()

	e_mean = np.mean(E, axis=0)

	if np.linalg.norm(e_mean) < threshold:
		break

	dq = Quaternion()
	dq.from_axis_angle(e_mean)

	q_bar = dq * q_bar
	q_bar.normalize()

	count += 1
	if count >= max_iters:
		break
```

Why this matters:
- This is the manifold-consistent analog of taking a mean in Euclidean UKF.
- It keeps the estimate on SO(3) while preserving unscented structure.

### 4) Measurement prediction, cross-covariance, and Kalman correction

This is the core UKF update block combining gravity prediction, gyro prediction, cross-covariance, and correction.

```python
for i in range(2*n):
	q_inv = sigma_q_k[i].inv()
	g_quat = Quaternion(0, g_world.tolist())
	g_body = q_inv * g_quat * sigma_q_k[i]
	Z_sigma[i, 0:3] = g_body.vec()

	Z_sigma[i, 3:6] = sigma_w_k[i]

	q_err = sigma_q_k[i] * mu_q_pred.inv()
	q_err.normalize()
	E_meas[i] = q_err.axis_angle()

y_hat = np.mean(Z_sigma, axis=0)

Sigma_yy = np.zeros((6,6))
for i in range(2*n):
	dy = Z_sigma[i] - y_hat
	Sigma_yy += np.outer(dy, dy)
Sigma_yy /= (2*n)
Sigma_yy += Q

Sigma_xy = np.zeros((6,6))
for i in range(2*n):
	dx = np.hstack((E_meas[i], sigma_w_k[i] - mu_w_pred))
	dy = Z_sigma[i] - y_hat
	Sigma_xy += np.outer(dx, dy)
Sigma_xy /= (2*n)

innovation = y_meas - y_hat
K = Sigma_xy @ np.linalg.inv(Sigma_yy)

delta = K @ innovation
delta_rot = delta[0:3]
delta_w   = delta[3:6]

dq = Quaternion()
dq.from_axis_angle(delta_rot)
mu_q = dq * mu_q_pred
mu_q.normalize()
mu_w = mu_w_pred + delta_w
```

Why this matters:
- The update is performed in minimal coordinates but applied on quaternion manifold.
- Accelerometer stabilizes gravity-aligned axes; gyroscope carries dynamic rotational content.

### 5) Runtime observation debiasing before filtering

This shows how estimated static biases are applied to incoming measurements.

```python
gyro_bias  = np.array([6.0548, 6.2, 5.05])  # [Wz, Wx, Wy]
accel_bias = np.array([-47.78023,-45.56192,45.752])

gyro_meas  = gyro  - gyro_bias
accel_meas = accel - accel_bias
```

Why this matters:
- Bias removal directly improves innovation quality and suppresses long-term drift.
- For real systems, this step is often the difference between stable and diverging attitude estimates.

### 6) Offline Vicon-referenced gyroscope bias estimation with masking

This excerpt from `bias.py` shows a practical calibration workflow used to estimate robust gyro and accel biases.

```python
omega_vicon = np.zeros((K - 2, 3))

for k in range(1, K - 1):
	dt = ts_use[k+1] - ts_use[k-1]
	Rdot = (R_use[k+1] - R_use[k-1]) / dt
	Omega = R_use[k].T @ Rdot

	omega_vicon[k-1] = np.array([
		Omega[2, 1],
		Omega[0, 2],
		Omega[1, 0]
	])

gyro_xyz = np.stack([
	gyro_use[1:K-1, 1],   # Wx
	gyro_use[1:K-1, 2],   # Wy
	gyro_use[1:K-1, 0]    # Wz
], axis=1)

omega_norm = np.linalg.norm(omega_vicon, axis=1)
gyro_mask = omega_norm < 0.05

accel_norm = np.linalg.norm(accel_mid, axis=1)
accel_mask = (omega_norm < 0.05) & (np.abs(accel_norm - 9.81) < 0.75)

gyro_bias_xyz = np.mean(gyro_xyz[gyro_mask] - omega_vicon[gyro_mask], axis=0)
```

Why this matters:
- Uses Vicon-derived angular-rate truth, not heuristics alone.
- Low-motion masking reduces contamination from dynamic acceleration and aggressive rotations.

### 7) Quaternion algebra core used by the filter

Quaternion multiplication is central to both process integration and correction composition.

```python
def __mul__(self, other):
	t0 = self.q[0]*other.q[0] - \
		 self.q[1]*other.q[1] - \
		 self.q[2]*other.q[2] - \
		 self.q[3]*other.q[3]
	t1 = self.q[0]*other.q[1] + \
		 self.q[1]*other.q[0] + \
		 self.q[2]*other.q[3] - \
		 self.q[3]*other.q[2]
	t2 = self.q[0]*other.q[2] - \
		 self.q[1]*other.q[3] + \
		 self.q[2]*other.q[0] + \
		 self.q[3]*other.q[1]
	t3 = self.q[0]*other.q[3] + \
		 self.q[1]*other.q[2] - \
		 self.q[2]*other.q[1] + \
		 self.q[3]*other.q[0]
	retval = Quaternion(t0, [t1, t2, t3])
	return retval
```

Why this matters:
- This is the primitive that enables state propagation, innovation composition, and frame transforms.

---


## Results

All plots compare UKF estimates against Vicon ground truth over a dynamic motion sequence (~35 seconds).

### Roll

![Roll Comparison](results/roll.png)

Strong tracking through large ±0.75 rad maneuvers. The UKF closely follows the Vicon reference with minimal phase lag, demonstrating that the accelerometer-gyroscope fusion is working correctly for the gravity-stabilized roll axis.

### Pitch

![Pitch Comparison](results/pitch.png)

Good tracking on large pitch excursions (±0.6 rad). Some noise amplification and lag is visible during rapid transitions around t=817–820s — consistent with linearization error during high angular rate periods.

### Yaw

![Yaw Comparison](results/yaw.png)

Yaw tracks well through t=811s then diverges. This is the expected failure mode: **yaw is weakly observable from accelerometer alone** since gravity has no horizontal component to anchor heading. The UKF accumulates gyroscope drift without a corrective measurement. Magnetometer or visual heading constraints would be required to stabilize yaw over long sequences.

### Summary

| Axis | Tracking Quality | Limiting Factor |
|------|-----------------|-----------------|
| Roll | Strong | — |
| Pitch | Good, some lag at high rates | Process model linearization at high ω |
| Yaw | Diverges after ~20s | Gravity-only unobservability |

---

## How to Run

From project root:

```bash
python ukf.py
```

To recompute/inspect biases:

```bash
python bias.py
```

To inspect calibration experiments and diagnostics:

```bash
python data_loader.py
python test.py
```
---


## Outputs and Validation

`ukf.py` reports:
- RMSE for roll/pitch/yaw against Vicon
- sanity checks for NaN/Inf
- comparison plots for roll, pitch, and yaw
---
