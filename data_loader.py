import numpy as np
from pathlib import Path

import os
print(os.getcwd())
import matplotlib.pyplot as plt
from quaternion import Quaternion   # change filename accordingly


PROJECT_ROOT = Path(__file__).resolve().parent
IMU_DIR = PROJECT_ROOT / "imu"
VICON_DIR = PROJECT_ROOT / "vicon"

data_num = 1
imu = np.load(IMU_DIR / f"imuBiased{data_num}.npy", allow_pickle=True).item()
accel = imu['accel']
gyro = imu['gyro']
T = np.shape(imu['ts'])[0]
#print(imu)

vicon = np.load(VICON_DIR / f"viconRot{data_num}.npy", allow_pickle=True).item()

#we need to plot the vicon data 
# we need to get the roll pitch and yaw from the vicon data

#print(vicon.keys())
for k in vicon.keys():
    arr = np.array(vicon[k])
    print(k, arr.shape)


#converting the vicon rotation matrix into a quaternion

R_all = vicon['rots']
#print(R_all.shape)
T=R_all.shape[0]

#shape of R_all is 5561,3,3
#so for the roll pitch and yaw we need 5561,3

rpy = np.zeros((T,3))
ts = vicon['ts'].squeeze()

for t in range(T):
    q = Quaternion()
    q.from_rotm(R_all[t])
    rpy[t] = q.euler_angles()

roll_vicon  = rpy[:, 0]
pitch_vicon = rpy[:, 1]
yaw   = rpy[:, 2]




# plt.figure()
# plt.plot(ts, roll)
# plt.xlabel("Time (s)")
# plt.ylabel("Roll (rad)")
# plt.title("Vicon Ground Truth - Roll")
# plt.grid()
# plt.show()

# plt.figure()
# plt.plot(ts, pitch)
# plt.xlabel("Time (s)")
# plt.ylabel("Pitch (rad)")
# plt.title("Vicon Ground Truth - Pitch")
# plt.grid()
# plt.show()

# plt.figure()
# plt.plot(ts, yaw)
# plt.xlabel("Time (s)")
# plt.ylabel("Yaw (rad)")
# plt.title("Vicon Ground Truth - Yaw")
# plt.grid()
# plt.show()


#now we need to process the accelerometer

# (5645,3)
# it has [Ax Ay Az]
#gravity always acts downwards
#need to calculate the roll and pitch for the accelerometer

#print(accel.shape[0])

g = 9.81
g_world = [0,0,g]

acc_body_true = np.zeros((T,3))

# Convert body-frame gravity -> IMU measurement frame (because IMU x,y are flipped)
S = np.diag([1.0, 1.0, 1.0]) 

for t in range(T):
    acc_body_true[t] =  (R_all[t].T @ g_world)

#now we have to find the average bias difference
              # adjust z sign too if needed
            
# print(acc_body_true.shape) 
# print(S.shape)         
acc_imu_true = (S @ acc_body_true.T).T       # (T,3)

#truncating to minimum length
#accel is in the IMU frame
N = min(accel.shape[0], acc_imu_true.shape[0])
bias_samples = accel[:N] - acc_imu_true[:N]
bias_accelerometer = bias_samples.mean(axis=0)

#BIAS IS IN THE IMU FRAME

bias_norm = np.linalg.norm(bias_accelerometer)
print("Bias vector:", bias_accelerometer)
print("Bias magnitude (m/s^2):", bias_norm)


#bias_samples = acc_body_true - accel
#bias = np.mean(bias_samples, axis=0)
print("Estimated bias (m/s^2):", bias_accelerometer)


N = min(accel.shape[0], acc_imu_true.shape[0])

ts = imu['ts'].squeeze()[:N]

ax_b = acc_body_true[:N, 0]
ay_b = acc_body_true[:N, 1]
az_b = acc_body_true[:N, 2]

#print("min|az| =", np.min(np.abs(az_b)))

roll_acc  = np.arctan2(ay_b, az_b)
pitch_acc = np.arctan2(-ax_b, np.sqrt(ay_b**2 + az_b**2))

plt.figure()
plt.plot(ts, roll_acc, label="roll accel")
plt.plot(vicon['ts'].squeeze()[:N], roll_vicon[:N], label="roll vicon")
plt.legend(); plt.grid(); plt.title("Roll"); plt.show()

plt.figure()
plt.plot(ts, pitch_acc, label="pitch accel")
plt.plot(vicon['ts'].squeeze()[:N], pitch_vicon[:N], label="pitch vicon")
plt.legend(); plt.grid(); plt.title("Pitch"); plt.show()


print(gyro.shape)
print(gyro)
#Estimating the bias of the Gyroscope

#timesteps = 5645
# gyro: [ Wz, Wx, Wy]

# minimum length of the vicon 

ts_v = vicon['ts'].squeeze()
T = R_all.shape[0]

omega_vicon = np.zeros((T-1, 3))

for k in range(T-1):
    dt = ts_v[k+1] - ts_v[k]
    
    Rdot = (R_all[k+1] - R_all[k]) / dt
    Omega = R_all[k].T @ Rdot   # this should be skew-symmetric
    #eq 4.14 from notes
    
    omega_x = Omega[2,1]
    omega_y = Omega[0,2]
    omega_z = Omega[1,0]
    
    omega_vicon[k] = np.array([omega_x, omega_y, omega_z])

gyro = imu['gyro']
N = min(gyro.shape[0]-1, omega_vicon.shape[0])

gyro_N = gyro[:N]

# reorder to [Wx, Wy, Wz]
gyro_xyz = np.stack([gyro_N[:,1], gyro_N[:,2], gyro_N[:,0]], axis=1)

omega_N = omega_vicon[:N]

gyro_bias = (gyro_xyz - omega_N).mean(axis=0)

print("Gyro bias [rad/s]:", gyro_bias)
print("Bias magnitude:", np.linalg.norm(gyro_bias))


# # ── GYRO: no reordering ────────────────────────────────────────────
# gyro_N = gyro[:N]   # raw [Wz, Wx, Wy] — do NOT reorder

# # Reorder omega_vicon to match raw gyro layout [Wz, Wx, Wy]
# omega_raw = np.stack([
#     omega_vicon[:N, 2],   # Wz → matches gyro col 0
#     omega_vicon[:N, 0],   # Wx → matches gyro col 1
#     omega_vicon[:N, 1]    # Wy → matches gyro col 2
# ], axis=1)

# gyro_bias_raw = (gyro_N - omega_raw).mean(axis=0)
# print("Gyro bias raw [Wz,Wx,Wy]:", gyro_bias_raw)

# # ── ACCEL: no S matrix ─────────────────────────────────────────────
# acc_body_true1 = np.zeros((T, 3))
# for t in range(T):
#     acc_body_true1[t] = R_all[t].T @ g_world   # body frame, no S

# N = min(accel.shape[0], acc_body_true1.shape[0])
# accel_bias_raw = (accel[:N] - acc_body_true1[:N]).mean(axis=0)
# print("Accel bias raw:", accel_bias_raw)

# At k=0, apply a known pure yaw rotation and check which euler angle changes

q_test = Quaternion()   # identity

# Simulate pure Wz rotation (yaw) using [Wx,Wy,Wz] convention
w_yaw_xyz = np.array([0.0, 0.0, 1.0])   # pure Wz in [Wx,Wy,Wz]
q_delta = Quaternion()
q_delta.from_axis_angle(w_yaw_xyz * 0.1)
q_after = q_test * q_delta
print("Pure Wz rotation euler:", q_after.euler_angles())
# Should change ONLY yaw (index 2), not roll or pitch

# Now simulate using raw order [Wz=1, Wx=0, Wy=0]
w_raw = np.array([1.0, 0.0, 0.0])   # col 0 = Wz in raw
wz, wx, wy = w_raw[0], w_raw[1], w_raw[2]
w_xyz2 = np.array([wx, wy, wz])     # reorder to [Wx,Wy,Wz] = [0,0,1]
q_delta2 = Quaternion()
q_delta2.from_axis_angle(w_xyz2 * 0.1)
q_after2 = q_test * q_delta2
print("Raw Wz→xyz euler:", q_after2.euler_angles())
# Should also change ONLY yaw