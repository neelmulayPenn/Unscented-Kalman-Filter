import math
import numpy as np
import scipy as scipy
import matplotlib.pyplot as plt
from pathlib import Path


from quaternion import Quaternion


PROJECT_ROOT = Path(__file__).resolve().parent
IMU_DIR = PROJECT_ROOT / "imu"
VICON_DIR = PROJECT_ROOT / "vicon"


def _load_imu(data_num):
    imu_path = IMU_DIR / f"imuBiased{data_num}.npy"
    if not imu_path.exists():
        raise FileNotFoundError(f"Missing IMU file: {imu_path}")
    return np.load(imu_path, allow_pickle=True).item()


def _load_vicon(data_num):
    vicon_path = VICON_DIR / f"viconRot{data_num}.npy"
    if not vicon_path.exists():
        raise FileNotFoundError(f"Missing Vicon file: {vicon_path}")
    return np.load(vicon_path, allow_pickle=True).item()

#data files are numbered on the server.
#for exmaple imuRaw1.mat, imuRaw2.mat and so on.
#write a function that takes in an input number (1 through 6)
#reads in the corresponding imu Data, and estimates
#roll pitch and yaw using an unscented kalman filter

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

    #getting the first 3 elements of Xi
    for i in range(2*n):
        x_3_vector = Xi[i, 0:3] #0,1,2
        x_omega = Xi[i, 3:6]  #3,4,5

        x3_quaternion = Quaternion()
        x3_quaternion.from_axis_angle(x_3_vector)

        #multiplying the mu_q with the x_quaternion
        qk = x3_quaternion * mu_q
        #qk =  mu_q * x3_quaternion
        qk.normalize()

        wk = mu_w + x_omega

        sig_q.append(qk)
        sig_w[i] = wk

    return sig_q, sig_w, Xi


def process_model(q, w, dt):
    #advancing by one timestep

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

    q_pred = q* q_delta
    #q_pred = q_delta*q
    q_pred.normalize()

    w_pred = w

    return q_pred, w_pred


    

def estimate_rot(data_num=1):
    #load data
    imu = _load_imu(data_num)
    vicon = _load_vicon(data_num)
    accel = imu['accel']
    gyro = imu['gyro']
    T = np.shape(imu['ts'])[0]
    R_all = vicon['rots']
    T_vicon = R_all.shape[0]
    q_vicon_hist = np.zeros((T_vicon, 4))
    ts_vicon = vicon['ts'].squeeze()

    for t in range(T_vicon):
        qv = Quaternion()
        qv.from_rotm(R_all[t])
        q_vicon_hist[t] = np.array([qv.scalar(), *qv.vec()])

    # your code goes here

    # gyro_xyz = np.stack([
    #     gyro[:, 1],   # Wx
    #     gyro[:, 2],   # Wy
    #     gyro[:, 0]    # Wz
    # ], axis=1)

    # gyro_bias = np.array([6.11525179, 5.23161458, 6.07587122])  # should match [Wx,Wy,Wz] order
    # gyro_cal = gyro_xyz - gyro_bias
    # S = np.diag([-1.0, -1.0, 1.0])
    # #gyro_meas = gyro_cal
    # #gyro_meas = gyro_cal[:, [1, 0, 2]]
    # gyro_body = (S @ gyro_xyz.T).T
    # #gyro_meas = gyro_body - gyro_bias
    # gyro_meas = gyro_xyz - gyro_bias
    

    # accel_bias = np.array([-47.19813233, -44.94156477, 45.76168317])
    # accel_cal = accel - accel_bias #IMU Frame
    
    # accel_meas = (S @ accel_cal.T).T                # BODY frame
    # #gyro_meas = (S @ gyro_cal.T).T
    # #accel_meas = accel_cal

    gyro_bias  = np.array([6.07587122, 6.11525179, 5.23161458])  # [Wz, Wx, Wy]
    accel_bias = np.array([-47.72910725, -45.58189301, 45.76168317])

    #BBBB
    # gyro_bias  = np.array([6.063, 6.61981, 5.0549])  # [Wz, Wx, Wy]
    # accel_bias = np.array([-47.6023,-45.6192,45.752])

    gyro_bias  = np.array([6.0548, 6.2, 5.05])  # [Wz, Wx, Wy]
    accel_bias = np.array([-47.78023,-45.56192,45.752])

    # static_samples = 200
    # gyro_bias  = gyro[:static_samples].mean(axis=0)
    # accel_bias = accel[:static_samples].mean(axis=0) - np.array([0.0, 0.0, 9.81])
    # print("gyro_bias",gyro_bias)
    # print("accel_bias",accel_bias)

    gyro_meas  = gyro  - gyro_bias
    accel_meas = accel - accel_bias

    #Initializing the covariance matrix
    #cov = np.diag([1.0]*6)
    cov = np.diag([0.05, 0.05, 0.05, 0.2, 0.2, 0.2])

    #initializing the mean
    # mean state
    mu_q = Quaternion()         # identity quaternion
    mu_w = np.zeros(3)

    # R = np.zeros((6,6))
    # R[3:,3:] = (gyro_noise) * np.eye(3)

    gyro_noise_rot = 0.001  # orientation drift (tune this up if yaw drifts)
    gyro_noise_w   = 0.01 # angular velocity noise

    R = np.zeros((6,6))
    R[0:3, 0:3] = gyro_noise_rot * np.eye(3)
    R[3:6, 3:6] = gyro_noise_w   * np.eye(3)


    accel_noise_xy = 1.0    # roll/pitch observable — trust more
    accel_noise_z  = 2.0 # yaw UNobservable  — trust accel z almost not at all
    gyro_meas_noise = 1.0

    Q = np.zeros((6, 6))
    Q[0, 0] = accel_noise_xy   # accel x
    Q[1, 1] = accel_noise_xy   # accel y
    Q[2, 2] = accel_noise_z    # accel z — inflate this to kill yaw correction
    Q[3:6, 3:6] = gyro_meas_noise * np.eye(3)

    R = 0.05 * np.diag([1, 1, 0.5, 1, 1, 0.2])
    Q = 0.1 * np.diag([1, 1, 0.5, 1, 1, 0.2])

    R = 0.05 * np.diag([1, 1, 0.5, 1, 1, 0.2])
    Q = 0.01 * np.diag([1, 1, 1, 1, 1, 1])
    

    
    # sigma points
    sigma_q, sigma_w, Xi = make_sigma_points(mu_q, mu_w, cov)

    # N = min(accel.shape[0], acc_imu_true.shape[0])

    #now we need to transform the sigma points
    dt = 1.0
    n = 6

    #EK equation 37

    Y_q = [None] * (2*n)
    Y_w = np.zeros((2*n, 3))

    ts = imu['ts'].squeeze()

    #error matrix 
    E = np.zeros((12,3))

    roll = np.zeros(T)
    pitch = np.zeros(T)
    yaw = np.zeros(T)

    q_mean_hist = np.zeros((T, 4))      # [qw, qx, qy, qz]
    w_mean_hist = np.zeros((T, 3))      # raw order [Wz, Wx, Wy]
    q_cov_diag_hist = np.zeros((T, 3))  # orientation error covariance diag
    w_cov_diag_hist = np.zeros((T, 3))  # angular velocity covariance diag

    # store initial orientation too
    rpy0 = mu_q.euler_angles()
    roll[0], pitch[0], yaw[0] = rpy0

    # After computing gyro_meas, before the filter loop:
    # print("=== GYRO DIAGNOSTIC ===")
    # print("Raw gyro[:,0] (Wz) bias:", gyro[:,0].mean())
    # print("Raw gyro[:,1] (Wx) bias:", gyro[:,1].mean())  
    # print("Raw gyro[:,2] (Wy) bias:", gyro[:,2].mean())
    # print("gyro_meas col means (should be ~0):", gyro_meas.mean(axis=0))
    # print("gyro_meas col stds:", gyro_meas.std(axis=0))

    # Add this right after computing accel_meas and gyro_meas, before the filter loop

    # print("=== FRAME DIAGNOSTIC ===")
    # print("accel_meas mean (at rest, one col should be ±9.81):")
    # print(accel_meas.mean(axis=0))
    # print()
    # print("gyro_meas mean (should all be ~0):")
    # print(gyro_meas.mean(axis=0))
    # print()

    # Load vicon for diagnostic only — remove before final submission
    #vicon = np.load(f"vicon/viconRot{data_num}.npy", allow_pickle=True).item()
    # R_all = vicon['rots']
    # T_vicon = R_all.shape[0]
    # rpy_vicon = np.zeros((T_vicon, 3))

    # for t in range(T_vicon):
    #     q = Quaternion()
    #     q.from_rotm(R_all[t])
    #     rpy_vicon[t] = q.euler_angles()

    # yaw_vicon = rpy_vicon[:, 2]

    # # Pure integration test
    # yaw_test = np.zeros(T)
    # for k in range(T-1):
    #     dt_test = ts[k+1] - ts[k]
    #     w = gyro_meas[k]
    #     w_xyz = np.array([w[1], w[2], w[0]])  # reorder [Wz,Wx,Wy] → [Wx,Wy,Wz]
    #     yaw_test[k+1] = yaw_test[k] + w_xyz[2] * dt_test  # integrate Wz

    # N = min(T, T_vicon)
    # plt.figure()
    # plt.plot(ts[:N], yaw_test[:N], label='integrated yaw')
    # plt.plot(vicon['ts'].squeeze()[:N], yaw_vicon[:N], label='vicon yaw')
    # plt.legend()
    # plt.title("Pure gyro integration vs vicon yaw")
    # plt.grid()
    # plt.show()

    # print("Integrated yaw final:", yaw_test[-1])
    # print("Vicon yaw final     :", yaw_vicon[-1])

    # print("Wz residual (w_xyz[2]) mean:", gyro_meas[:, 0].mean())
    # # col 0 of raw = Wz, which becomes w_xyz[2] after reorder
    # # this should be very close to 0
    # # multiply by sequence length to see total drift:
    # print("Expected drift:", gyro_meas[:, 0].mean() * (ts[-1] - ts[0]), "rad")
    # # Try different static window sizes

    q_mean_hist[0] = np.array([mu_q.scalar(), *mu_q.vec()])
    w_mean_hist[0] = mu_w
    q_cov_diag_hist[0] = np.diag(cov)[0:3]
    w_cov_diag_hist[0] = np.diag(cov)[3:6]

    #FILTER LOOP
    for k in range(T-1):

        #getting the timesteps
        dt = ts[k+1] - ts[k]

        #adding the noise to the covariance
        cov_aug = cov + R * dt

        #Making the sigma points 
        sigma_q, sigma_w, Xi = make_sigma_points(mu_q, mu_w, cov_aug)

        # propagate sigma points - EK equation 37
        Y_q = [None] * 12
        Y_w = np.zeros((12,3))

        for i in range(2*n):

            q_i = sigma_q[i]
            w_i = sigma_w[i]

            #applying the model dynamics
            q_pred, w_pred = process_model(q_i, w_i, dt)

            Y_q[i] = q_pred
            Y_w[i] = w_pred

        #we need to convert these points into a Gaussian now
        #quaternion mean guess
        q_bar = Quaternion(mu_q.scalar(), mu_q.vec().copy())
        q_bar.normalize()
        #Error matrix
        E = np.zeros((2*n, 3))
        threshold = 1e-5
        max_iters = 50
        count = 0

        while True:
            # Step (i): compute error vectors
            for i in range(2*n):
                q_err = Y_q[i] * q_bar.inv()
                q_err.normalize()
                E[i] = q_err.axis_angle()

            # Step (ii): average error
            e_mean = np.mean(E, axis=0)

            # Step (iii): stop if small enough
            if np.linalg.norm(e_mean) < threshold:
                break

            # otherwise update q_bar
            dq = Quaternion()
            dq.from_axis_angle(e_mean)

            q_bar = dq * q_bar
            q_bar.normalize()

            #safety for the loop
            count += 1
            if count >= max_iters:
                break

        #k+1 terms
        mu_q_pred = q_bar
        mu_w_pred = np.mean(Y_w, axis=0)


        # recompute final quaternion error vectors
        for i in range(2*n):
            q_err = Y_q[i] * mu_q_pred.inv()
            q_err.normalize()
            E[i] = q_err.axis_angle()

        #the covariance prediction
        cov_pred = np.zeros((6,6))

        for i in range(2*n):
            #using normal euclidean algebra to calculate dw
            dw = Y_w[i] - mu_w_pred

            #dx = [ex, ey, ez, dwx, dwy, dwz]
            dx = np.hstack((E[i], dw))
            #outer product as per the formula
            cov_pred += np.outer(dx, dx)

        cov_pred /= (2*n)

        # Measurement Step
        # generate sigma points again from predicted Gaussian
        # Measurement Step
        sigma_q_k, sigma_w_k, Xi_k = make_sigma_points(mu_q_pred, mu_w_pred, cov_pred)

        # measurement noise covariance 3.0 and 1.5 and squared
        # accel_meas_noise = 3.0
        # gyro_meas_noise = 1.5

        # Q = np.zeros((6,6))
        # Q[0:3, 0:3] = (accel_meas_noise) * np.eye(3)
        # Q[3:6, 3:6] = (gyro_meas_noise) * np.eye(3)

        g_world = np.array([0.0, 0.0, 9.81])

        # predicted measurements from sigma points
        Z_sigma = np.zeros((2*n, 6))
        E_meas = np.zeros((2*n, 3))

        for i in range(2*n):
            # ----- predicted accelerometer measurement -----
            q_inv = sigma_q_k[i].inv()
            g_quat = Quaternion(0, g_world.tolist())
            g_body = q_inv * g_quat * sigma_q_k[i]
            Z_sigma[i, 0:3] = g_body.vec()

            # ----- predicted gyro measurement -----
            Z_sigma[i, 3:6] = sigma_w_k[i]

            # ----- state deviation for cross covariance -----
            q_err = sigma_q_k[i] * mu_q_pred.inv()
            q_err.normalize()
            E_meas[i] = q_err.axis_angle()

        # predicted mean measurement
        y_hat = np.mean(Z_sigma, axis=0)   # shape (6,)

        # measurement covariance
        Sigma_yy = np.zeros((6,6))
        for i in range(2*n):
            dy = Z_sigma[i] - y_hat
            Sigma_yy += np.outer(dy, dy)

        Sigma_yy /= (2*n)
        Sigma_yy += Q

        # cross covariance
        Sigma_xy = np.zeros((6,6))
        for i in range(2*n):
            dx = np.hstack((E_meas[i], sigma_w_k[i] - mu_w_pred))   # shape (6,)
            dy = Z_sigma[i] - y_hat                                 # shape (6,)
            Sigma_xy += np.outer(dx, dy)

        Sigma_xy /= (2*n)

        # real measurement vector
        y_meas = np.hstack((accel_meas[k+1], gyro_meas[k+1]))   # use k+1 after prediction

        # innovation
        innovation = y_meas - y_hat

        # Kalman gain
        K = Sigma_xy @ np.linalg.inv(Sigma_yy)
        

        # correction
        delta = K @ innovation
        delta_rot = delta[0:3]
        delta_w   = delta[3:6]

        dq = Quaternion()
        dq.from_axis_angle(delta_rot)

        mu_q = dq * mu_q_pred
        mu_q.normalize()


        rpy = mu_q.euler_angles()
        roll[k+1] = rpy[0]
        pitch[k+1] = rpy[1]
        yaw[k+1] = rpy[2]

        mu_w = mu_w_pred + delta_w

        cov = cov_pred - K @ Sigma_yy @ K.T
        #cov = 0.5 * (cov + cov.T)
        cov = 0.5 * (cov + cov.T)                        # force symmetry
        cov += 1e-6 * np.eye(6) 

        q_mean_hist[k+1] = np.array([mu_q.scalar(), *mu_q.vec()])
        w_mean_hist[k+1] = mu_w
        q_cov_diag_hist[k+1] = np.diag(cov)[0:3]
        w_cov_diag_hist[k+1] = np.diag(cov)[3:6]

        

        # if k % 200 == 0:
        #     print("k =", k)
        #     print("||innovation|| =", np.linalg.norm(innovation))
        #     print("||K|| =", np.linalg.norm(K))
        #     print("diag(cov_pred) =", np.diag(cov_pred))
        #     print("diag(Sigma_yy) =", np.diag(Sigma_yy))


    # roll, pitch, yaw are numpy arrays of length T
    # print("accel noise",accel_meas_noise)
    # print("gyro noise",gyro_meas_noise)
    # print("R noise", gyro_noise)

    #return roll,pitch,yaw
    return {
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
        "q_mean_hist": q_mean_hist,
        "w_mean_hist": w_mean_hist,
        "q_cov_diag_hist": q_cov_diag_hist,
        "w_cov_diag_hist": w_cov_diag_hist,
        "gyro_meas": gyro_meas,
        "ts_imu": ts,
        "q_vicon_hist": q_vicon_hist,
        "ts_vicon": ts_vicon
    }






def main():
    data_num = 2

    # Run UKF
    #roll, pitch, yaw = estimate_rot(data_num=data_num)


    results = estimate_rot(data_num=data_num)

    roll = results["roll"]
    pitch = results["pitch"]
    yaw = results["yaw"]

    q_mean_hist = results["q_mean_hist"]
    w_mean_hist = results["w_mean_hist"]
    q_cov_diag_hist = results["q_cov_diag_hist"]
    w_cov_diag_hist = results["w_cov_diag_hist"]
    gyro_meas = results["gyro_meas"]
    ts_imu = results["ts_imu"]
    q_vicon_hist = results["q_vicon_hist"]
    ts_vicon = results["ts_vicon"]

    print("Finished estimate_rot()")
    print("roll shape :", roll.shape)
    print("pitch shape:", pitch.shape)
    print("yaw shape  :", yaw.shape)

    print("First 5 roll values :", roll[:5])
    print("First 5 pitch values:", pitch[:5])
    print("First 5 yaw values  :", yaw[:5])

    # Basic sanity checks
    print("\nSanity checks")
    print("Any NaN in roll? ", np.isnan(roll).any())
    print("Any NaN in pitch?", np.isnan(pitch).any())
    print("Any NaN in yaw?  ", np.isnan(yaw).any())

    print("Any inf in roll? ", np.isinf(roll).any())
    print("Any inf in pitch?", np.isinf(pitch).any())
    print("Any inf in yaw?  ", np.isinf(yaw).any())

    # Load Vicon for comparison
    #vicon = np.load(f"vicon/viconRot{data_num}.npy", allow_pickle=True).item()
    vicon = np.load(rf'C:\Users\neelm\Penn\ESE 6500 Learning in Robotics\hw2\p2\vicon\viconRot{data_num}.npy', allow_pickle=True).item()
    R_all = vicon['rots']
    ts_vicon = vicon['ts'].squeeze()

    T_vicon = R_all.shape[0]
    rpy_vicon = np.zeros((T_vicon, 3))

    for t in range(T_vicon):
        q = Quaternion()
        q.from_rotm(R_all[t])
        rpy_vicon[t] = q.euler_angles()

    roll_vicon = rpy_vicon[:, 0]
    pitch_vicon = rpy_vicon[:, 1]
    yaw_vicon = rpy_vicon[:, 2]

    # Load IMU timestamps
    #imu = np.load(f"imu/imuBiased{data_num}.npy", allow_pickle=True).item()
    imu = np.load(rf'C:\Users\neelm\Penn\ESE 6500 Learning in Robotics\hw2\p2\imu\imuBiased{data_num}.npy', allow_pickle=True).item()
    ts_imu = imu['ts'].squeeze()

    # Compare only over common length
    N = min(len(roll), len(roll_vicon))
    print("\nComparison length:", N)

    # RMSE
    roll_rmse = np.sqrt(np.mean((roll[:N] - roll_vicon[:N])**2))
    pitch_rmse = np.sqrt(np.mean((pitch[:N] - pitch_vicon[:N])**2))
    yaw_rmse = np.sqrt(np.mean((yaw[:N] - yaw_vicon[:N])**2))

    print("Roll RMSE :", roll_rmse)
    print("Pitch RMSE:", pitch_rmse)
    print("Yaw RMSE  :", yaw_rmse)

    # Plots
    plt.figure()
    plt.plot(ts_imu[:N], roll[:N], label="UKF Roll")
    plt.plot(ts_vicon[:N], roll_vicon[:N], label="Vicon Roll")
    plt.xlabel("Time (s)")
    plt.ylabel("Roll (rad)")
    plt.title("Roll Comparison")
    plt.legend()
    plt.grid()

    plt.figure()
    plt.plot(ts_imu[:N], pitch[:N], label="UKF Pitch")
    plt.plot(ts_vicon[:N], pitch_vicon[:N], label="Vicon Pitch")
    plt.xlabel("Time (s)")
    plt.ylabel("Pitch (rad)")
    plt.title("Pitch Comparison")
    plt.legend()
    plt.grid()

    plt.figure()
    plt.plot(ts_imu[:N], yaw[:N], label="UKF Yaw")
    plt.plot(ts_vicon[:N], yaw_vicon[:N], label="Vicon Yaw")
    plt.xlabel("Time (s)")
    plt.ylabel("Yaw (rad)")
    plt.title("Yaw Comparison")
    plt.legend()
    plt.grid()

    



    Nq = min(len(ts_imu), len(ts_vicon), q_mean_hist.shape[0], q_vicon_hist.shape[0])

    # quat_labels = ['qw', 'qx', 'qy', 'qz']
    # for i in range(4):
    #     plt.figure()
    #     plt.plot(ts_imu[:Nq], q_mean_hist[:Nq, i], label=f'UKF {quat_labels[i]}')
    #     plt.plot(ts_vicon[:Nq], q_vicon_hist[:Nq, i], label=f'Vicon {quat_labels[i]}')
    #     plt.xlabel("Time (s)")
    #     plt.ylabel(quat_labels[i])
    #     plt.title(f"Quaternion Component {quat_labels[i]}: UKF vs Vicon")
    #     plt.legend()
    #     plt.grid()

    # qcov_labels = ['rot_x var', 'rot_y var', 'rot_z var']
    # for i in range(3):
    #     plt.figure()
    #     plt.plot(ts_imu, q_cov_diag_hist[:, i])
    #     plt.xlabel("Time (s)")
    #     plt.ylabel("Variance")
    #     plt.title(f"Quaternion Error Covariance Diagonal: {qcov_labels[i]}")
    #     plt.grid()

    # w_labels = ['Wz', 'Wx', 'Wy']
    # for i in range(3):
    #     plt.figure()
    #     plt.plot(ts_imu, w_mean_hist[:, i], label=f'UKF mean {w_labels[i]}')
    #     plt.xlabel("Time (s)")
    #     plt.ylabel("Angular velocity (rad/s)")
    #     plt.title(f"Angular Velocity Mean: {w_labels[i]}")
    #     plt.legend()
    #     plt.grid()

    # for i in range(3):
    #     plt.figure()
    #     plt.plot(ts_imu, w_cov_diag_hist[:, i])
    #     plt.xlabel("Time (s)")
    #     plt.ylabel("Variance")
    #     plt.title(f"Angular Velocity Covariance Diagonal: {w_labels[i]}")
    #     plt.grid()

    # for i in range(3):
    #     plt.figure()
    #     plt.plot(ts_imu, gyro_meas[:, i])
    #     plt.xlabel("Time (s)")
    #     plt.ylabel("Angular velocity (rad/s)")
    #     plt.title(f"Gyroscope Reading (debiased): {w_labels[i]}")
    #     plt.grid()

    
    # fig, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    # quat_labels = ['qw', 'qx', 'qy', 'qz']

    # for i in range(4):
    #     axs[i].plot(ts_imu[:Nq], q_mean_hist[:Nq, i], label=f'UKF {quat_labels[i]}')
    #     axs[i].plot(ts_vicon[:Nq], q_vicon_hist[:Nq, i], label=f'Vicon {quat_labels[i]}')
    #     axs[i].set_ylabel(quat_labels[i])
    #     axs[i].grid()
    #     axs[i].legend()

    # axs[-1].set_xlabel("Time (s)")
    # fig.suptitle("Quaternion Mean: UKF vs Vicon")
    # plt.tight_layout()

    ts_imu   = imu['ts'].squeeze()
    ts_vicon = vicon['ts'].squeeze()
    T = np.shape(imu['ts'])[0]
    N        = min(T, T_vicon)

    # ── Plot 1: Quaternion mean vs Vicon quaternion ───────────────────────
    fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    q_labels = ['q0 (scalar)', 'q1 (x)', 'q2 (y)', 'q3 (z)']
    for i in range(4):
        axs[i].plot(ts_imu[:N],   q_mean_hist[:N, i],  label='UKF')
        axs[i].plot(ts_vicon[:N], q_vicon_hist[:N, i], label='Vicon', linestyle='--')
        axs[i].set_ylabel(q_labels[i])
        axs[i].legend()
        axs[i].grid()
    axs[-1].set_xlabel("Time (s)")
    fig.suptitle("Quaternion Mean: UKF vs Vicon")
    plt.tight_layout()

    # ── Plot 2: Quaternion covariance diagonal ────────────────────────────
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    q_cov_labels = ['Orientation var (x)', 'Orientation var (y)', 'Orientation var (z)']
    for i in range(3):
        axs[i].plot(ts_imu[:N], q_cov_diag_hist[:N, i])
        axs[i].set_ylabel(q_cov_labels[i])
        axs[i].grid()
    axs[-1].set_xlabel("Time (s)")
    fig.suptitle("Quaternion Error Covariance Diagonal")
    plt.tight_layout()

    # ── Plot 3: Angular velocity mean vs gyro measurements ────────────────
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    w_labels = ['Wz (raw col0)', 'Wx (raw col1)', 'Wy (raw col2)']
    for i in range(3):
        axs[i].plot(ts_imu[:N], w_mean_hist[:N, i],  label='UKF mu_w')
        axs[i].plot(ts_imu[:N], gyro_meas[:N, i],    label='Gyro meas', alpha=0.5)
        axs[i].set_ylabel(f'{w_labels[i]} (rad/s)')
        axs[i].legend()
        axs[i].grid()
    axs[-1].set_xlabel("Time (s)")
    fig.suptitle("Angular Velocity Mean vs Gyro Measurements")
    plt.tight_layout()

    # ── Plot 4: Angular velocity covariance diagonal ──────────────────────
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for i in range(3):
        axs[i].plot(ts_imu[:N], w_cov_diag_hist[:N, i])
        axs[i].set_ylabel(f'{w_labels[i]} variance')
        axs[i].grid()
    axs[-1].set_xlabel("Time (s)")
    fig.suptitle("Angular Velocity Covariance Diagonal")
    plt.tight_layout()

    ts_imu   = imu['ts'].squeeze()
    ts_vicon = vicon['ts'].squeeze()
    N        = min(T, T_vicon)

    # ── Plot 1: Quaternion mean ± std vs Vicon ───────────────────────────
    euler_labels = ['Roll (rad)', 'Pitch (rad)', 'Yaw (rad)']
    vicon_euler  = [roll_vicon, pitch_vicon, yaw_vicon]

    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for i in range(3):
        mean = q_euler_hist[:N, i]
        std  = q_cov_std_hist[:N, i]

        axs[i].plot(ts_imu[:N], mean, 
                    color='blue', label='UKF mean', linewidth=1.5)
        axs[i].fill_between(ts_imu[:N],
                            mean - std,
                            mean + std,
                            alpha=0.3, color='blue', label='UKF ± 1σ')
        axs[i].plot(ts_vicon[:N], vicon_euler[i][:N],
                    color='orange', linestyle='--', 
                    label='Vicon', linewidth=1.5)
        axs[i].set_ylabel(euler_labels[i])
        axs[i].legend(loc='upper right')
        axs[i].grid()

    axs[-1].set_xlabel("Time (s)")
    fig.suptitle("Quaternion Euler Angles: Mean ± 1σ vs Vicon")
    plt.tight_layout()
    plt.savefig("quat_mean_std.png", dpi=150, bbox_inches='tight')

    # ── Plot 2: Angular velocity mean ± std vs gyro ──────────────────────
    w_labels = ['Wz (rad/s)', 'Wx (rad/s)', 'Wy (rad/s)']

    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for i in range(3):
        mean = w_mean_hist[:N, i]
        std  = w_cov_std_hist[:N, i]

        axs[i].plot(ts_imu[:N], mean,
                    color='blue', label='UKF mean', linewidth=1.5)
        axs[i].fill_between(ts_imu[:N],
                            mean - std,
                            mean + std,
                            alpha=0.3, color='blue', label='UKF ± 1σ')
        axs[i].plot(ts_imu[:N], gyro_meas[:N, i],
                    color='orange', alpha=0.6,
                    label='Gyro meas', linewidth=0.8)
        axs[i].set_ylabel(w_labels[i])
        axs[i].legend(loc='upper right')
        axs[i].grid()

    axs[-1].set_xlabel("Time (s)")
    fig.suptitle("Angular Velocity: Mean ± 1σ vs Gyro Measurements")
    plt.tight_layout()
    plt.savefig("omega_mean_std.png", dpi=150, bbox_inches='tight')

    plt.show()


    plt.show()



if __name__ == "__main__":
    main()