import numpy as np
from pathlib import Path
from quaternion import Quaternion


PROJECT_ROOT = Path(__file__).resolve().parent
IMU_DIR = PROJECT_ROOT / "imu"
VICON_DIR = PROJECT_ROOT / "vicon"

all_gyro_biases  = []
all_accel_biases = []

for data_num in range(1, 7):
    try:
        imu_path = IMU_DIR / f"imuBiased{data_num}.npy"
        vicon_path = VICON_DIR / f"viconRot{data_num}.npy"
        imu = np.load(imu_path, allow_pickle=True).item()
        vicon = np.load(vicon_path, allow_pickle=True).item()
    except FileNotFoundError:
        print(f"Dataset {data_num} not found")
        continue

    accel = imu['accel']         # [Ax, Ay, Az]
    gyro  = imu['gyro']          # raw order [Wz, Wx, Wy]
    R_all = vicon['rots']
    ts_v  = vicon['ts'].squeeze()

    # -----------------------------
    # Match all streams to common length
    # -----------------------------
    K = min(accel.shape[0], gyro.shape[0], R_all.shape[0], ts_v.shape[0])

    accel_use = accel[:K]
    gyro_use  = gyro[:K]
    R_use     = R_all[:K]
    ts_use    = ts_v[:K]

    # -----------------------------
    # True gravity in body frame
    # -----------------------------
    g_world = np.array([0.0, 0.0, 9.81])   # try [0,0,-9.81] too if signs look wrong
    acc_true = np.array([R_use[t].T @ g_world for t in range(K)])

    # -----------------------------
    # Gyro bias: centered-difference Vicon angular velocity
    # valid on interior samples only
    # -----------------------------
    omega_vicon = np.zeros((K - 2, 3))
    ts_mid = ts_use[1:-1]

    for k in range(1, K - 1):
        dt = ts_use[k+1] - ts_use[k-1]
        Rdot = (R_use[k+1] - R_use[k-1]) / dt
        Omega = R_use[k].T @ Rdot

        # [Wx, Wy, Wz]
        omega_vicon[k-1] = np.array([
            Omega[2, 1],
            Omega[0, 2],
            Omega[1, 0]
        ])

    # gyro raw [Wz, Wx, Wy] -> [Wx, Wy, Wz]
    gyro_xyz = np.stack([
        gyro_use[1:K-1, 1],   # Wx
        gyro_use[1:K-1, 2],   # Wy
        gyro_use[1:K-1, 0]    # Wz
    ], axis=1)

    # match accel to same interior indexing
    accel_mid = accel_use[1:K-1]
    acc_true_mid = acc_true[1:K-1]

    # -----------------------------
    # Masks
    # -----------------------------
    # 1. gyro mask: low true angular velocity
    omega_norm = np.linalg.norm(omega_vicon, axis=1)
    gyro_mask = omega_norm < 0.05   # tune: try 0.03, 0.05, 0.1

    # 2. accel mask:
    # low angular motion AND measured accel magnitude near gravity
    accel_norm = np.linalg.norm(accel_mid, axis=1)
    accel_mask = (omega_norm < 0.05) & (np.abs(accel_norm - 9.81) < 0.75)

    print(f"\nDataset {data_num}:")
    print("  total interior samples:", K - 2)
    print("  gyro mask samples:", np.sum(gyro_mask))
    print("  accel mask samples:", np.sum(accel_mask))

    # fallback if mask is too strict
    if np.sum(gyro_mask) == 0:
        print("  gyro mask empty, falling back to all samples")
        gyro_mask = np.ones(K - 2, dtype=bool)

    if np.sum(accel_mask) == 0:
        print("  accel mask empty, falling back to low-motion-only mask")
        accel_mask = (omega_norm < 0.1)

    if np.sum(accel_mask) == 0:
        print("  accel fallback mask still empty, using all samples")
        accel_mask = np.ones(K - 2, dtype=bool)

    # -----------------------------
    # Bias estimates
    # -----------------------------
    # gyro bias in [Wx, Wy, Wz]
    gyro_bias_xyz = np.mean(gyro_xyz[gyro_mask] - omega_vicon[gyro_mask], axis=0)

    # convert back to raw order [Wz, Wx, Wy]
    gyro_bias_raw = np.array([
        gyro_bias_xyz[2],   # Wz
        gyro_bias_xyz[0],   # Wx
        gyro_bias_xyz[1]    # Wy
    ])

    # accel bias in [Ax, Ay, Az]
    accel_bias = np.mean(accel_mid[accel_mask] - acc_true_mid[accel_mask], axis=0)

    all_gyro_biases.append(gyro_bias_raw)
    all_accel_biases.append(accel_bias)

    print(f"  gyro_bias_raw [Wz, Wx, Wy] = {gyro_bias_raw}")
    print(f"  accel_bias [Ax, Ay, Az]    = {accel_bias}")

print("\n=== FINAL AVERAGED BIAS ===")
gyro_mean  = np.mean(all_gyro_biases, axis=0)
accel_mean = np.mean(all_accel_biases, axis=0)

print(f"gyro_bias  = np.array({list(gyro_mean)})   # raw order [Wz, Wx, Wy]")
print(f"accel_bias = np.array({list(accel_mean)})  # [Ax, Ay, Az]")