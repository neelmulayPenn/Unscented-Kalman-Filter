import math
import numpy as np
from scipy import io
import matplotlib.pyplot as plt
from quaternion import Quaternion
# from scipy.optimize import minimize
from scipy.interpolate import interp1d


def estimate_rot(data_num=1):
    imu = io.loadmat('imu/imuRaw'+str(data_num)+'.mat')
    # vicon = io.loadmat('vicon/viconRot'+str(data_num)+'.mat')
    accel = imu['vals'][0:3,:].T
    gyro = np.roll(imu['vals'][3:6,:].T, shift=-1, axis=1)
    T = np.shape(imu['ts'])[1]

    # accel_vicon_g, accel_vicon_euler, accel_vicon_q, gyro_vicon = get_vicon_data(imu, vicon)

    # interpolation_function_accel = interp1d(vicon['ts'].flatten(), accel_vicon_g, axis=0, kind='nearest', fill_value='extrapolate')
    # accel_vicon_interpolated = interpolation_function_accel(imu['ts'].flatten())

    # interpolation_function_gyro = interp1d(vicon['ts'].flatten(), gyro_vicon, axis=0, kind='nearest', fill_value='extrapolate')
    # gyro_vicon_interpolated = interpolation_function_gyro(imu['ts'].flatten())

    # alpha, beta, accel_calibrated = calibrate('accelerometer', accel, accel_vicon_interpolated)
    accel_calibrated = calibrate('accelerometer', accel)

    # alpha, beta, gyro_calibrated = calibrate('gyroscope', gyro, gyro_vicon_interpolated)
    gyro_calibrated = calibrate('gyroscope', gyro)

    roll = np.zeros(T)
    pitch = np.zeros(T)
    yaw = np.zeros(T)

    roll_stddev = np.zeros(T)
    pitch_stddev = np.zeros(T)
    yaw_stddev = np.zeros(T)

    roll_rate = np.zeros(T)
    pitch_rate = np.zeros(T)
    yaw_rate = np.zeros(T)

    roll_rate_stddev = np.zeros(T)
    pitch_rate_stddev = np.zeros(T)
    yaw_rate_stddev = np.zeros(T)

    mu_q_1 = np.zeros(T)
    mu_q_2 = np.zeros(T)
    mu_q_3 = np.zeros(T)
    mu_q_4 = np.zeros(T)

    mu_q = Quaternion()
    mu_w = np.zeros(3)
    mu = np.concatenate((mu_q.q, mu_w)).reshape(-1, 1)
    sigma = np.eye(6)

    for time_step in range(T):
        R = 0.05 * np.diag([1, 1, 0.5, 1, 1, 0.2])
        Q = 0.1 * np.diag([1, 1, 0.5, 1, 1, 0.2])

        if time_step == 0:
            dt = 0
        else:
            dt = imu['ts'].flatten()[time_step] - imu['ts'].flatten()[time_step - 1]
        
        sigma = sigma + R * dt

        sigma_points = generate_sigma_points(mu_q, mu_w, sigma)

        sigma_points_propagated = propagate_process(sigma_points, dt)

        mu_q, mu_w, sigma, W = compute_mean_covariance_process(sigma_points_propagated, mu_q)
        
        sigma_points = generate_sigma_points(mu_q, mu_w, sigma)
        
        sigma_points_propagated = propagate_measurement(sigma_points)

        mu_q, mu_w, sigma = compute_mean_covariance_measurement(sigma_points_propagated, accel_calibrated[time_step], gyro_calibrated[time_step], Q, mu_q, mu_w, sigma, W)

        roll[time_step] = mu_q.euler_angles()[0]
        pitch[time_step] = mu_q.euler_angles()[1]
        yaw[time_step] = mu_q.euler_angles()[2]

        roll_stddev[time_step] = sigma[0, 0] ** 0.5
        pitch_stddev[time_step] = sigma[1, 1] ** 0.5
        yaw_stddev[time_step] = sigma[2, 2] ** 0.5

        roll_rate[time_step] = mu_w[0]
        pitch_rate[time_step] = mu_w[1]
        yaw_rate[time_step] = mu_w[2]

        roll_rate_stddev[time_step] = sigma[3, 3] ** 0.5
        pitch_rate_stddev[time_step] = sigma[4, 4] ** 0.5
        yaw_rate_stddev[time_step] = sigma[5, 5] ** 0.5

        mu_q_1[time_step] = mu_q.q[0]
        mu_q_2[time_step] = mu_q.q[1]
        mu_q_3[time_step] = mu_q.q[2]
        mu_q_4[time_step] = mu_q.q[3]

        print(time_step)

    # # Plot calibration results
    # plt.figure(figsize=(12, 8))
    
    # # Accelerometer comparison per axis
    # for i, axis in enumerate(['X', 'Y', 'Z']):
    #     plt.subplot(3, 1, i + 1)
    #     # plt.plot(imu['ts'].flatten(), accel[:, i], label='Raw IMU')
    #     plt.plot(imu['ts'].flatten(), accel_vicon_interpolated[:, i], label='Vicon', linestyle='dashed')
    #     plt.plot(imu['ts'].flatten(), accel_calibrated[:, i], label='Calibrated IMU', linestyle='dotted')
    #     plt.xlabel('Time (s)')
    #     plt.ylabel('Acceleration (m/s^2)')
    #     plt.title(f'Accelerometer Calibration Results - {axis} Axis')
    #     plt.legend()
    
    # plt.tight_layout()
    # plt.show()
    
    # # Plot calibration results
    # plt.figure(figsize=(12, 8))
    
    # # Accelerometer comparison per axis
    # for i, axis in enumerate(['X', 'Y', 'Z']):
    #     plt.subplot(3, 1, i + 1)
    #     # plt.plot(imu['ts'].flatten(), accel[:, i], label='Raw IMU')
    #     plt.plot(imu['ts'].flatten(), gyro_vicon_interpolated[:, i], label='Vicon', linestyle='dashed')
    #     plt.plot(imu['ts'].flatten(), gyro_calibrated[:, i], label='Calibrated IMU', linestyle='dotted')
    #     plt.xlabel('Time (s)')
    #     plt.ylabel('Angular Velocity (rad/s)')
    #     plt.title(f'Gyroscope Calibration Results - {axis} Axis')
    #     plt.legend()
    
    # plt.tight_layout()
    # plt.show()

    # # Plot comparison of roll, pitch, and yaw
    # plt.figure(figsize=(12, 6))
    # plt.subplot(3, 1, 1)
    # plt.plot(imu['ts'].flatten(), roll, label='UKF Roll', linestyle='-', color='b')
    # plt.plot(vicon['ts'].flatten(), accel_vicon_euler[:, 0], label='Vicon Accel Roll', linestyle='--', color='c')
    # plt.fill_between(imu['ts'].flatten(), roll - roll_stddev, roll + roll_stddev, color='b', alpha=0.3)
    # plt.xlabel('Time (s)')
    # plt.ylabel('Roll (rad)')
    # plt.legend()
    # plt.grid()

    # plt.subplot(3, 1, 2)
    # plt.plot(imu['ts'].flatten(), pitch, label='UKF Pitch', linestyle='-', color='g')
    # plt.plot(vicon['ts'].flatten(), accel_vicon_euler[:, 1], label='Vicon Accel Pitch', linestyle='--', color='y')
    # plt.fill_between(imu['ts'].flatten(), pitch - pitch_stddev, pitch + pitch_stddev, color='g', alpha=0.3)
    # plt.xlabel('Time (s)')
    # plt.ylabel('Pitch (rad)')
    # plt.legend()
    # plt.grid()

    # plt.subplot(3, 1, 3)
    # plt.plot(imu['ts'].flatten(), yaw, label='UKF Yaw', linestyle='-', color='r')
    # plt.plot(vicon['ts'].flatten(), accel_vicon_euler[:, 2], label='Vicon Accel Yaw', linestyle='--', color='m')
    # plt.fill_between(imu['ts'].flatten(), yaw - yaw_stddev, yaw + yaw_stddev, color='r', alpha=0.3)
    # plt.xlabel('Time (s)')
    # plt.ylabel('Yaw (rad)')
    # plt.legend()
    # plt.grid()

    # plt.suptitle('Comparison of UKF and Vicon Euler Angles')
    # plt.show()

    # # Plot comparison of roll, pitch, and yaw rates
    # plt.figure(figsize=(12, 6))
    # plt.subplot(3, 1, 1)
    # plt.plot(imu['ts'].flatten(), roll_rate, label='UKF Roll Rate', linestyle='-', color='b')
    # plt.plot(imu['ts'].flatten(), gyro_calibrated[:, 0], label='Gyro Roll Rate', linestyle='--', color='c')
    # plt.fill_between(imu['ts'].flatten(), roll_rate - roll_rate_stddev, roll_rate + roll_rate_stddev, color='b', alpha=0.3)
    # plt.xlabel('Time (s)')
    # plt.ylabel('Angular Velocity (rad/s)')
    # plt.legend()
    # plt.grid()

    # plt.subplot(3, 1, 2)
    # plt.plot(imu['ts'].flatten(), pitch_rate, label='UKF Pitch Rate', linestyle='-', color='g')
    # plt.plot(imu['ts'].flatten(), gyro_calibrated[:, 1], label='Gyro Pitch Rate', linestyle='--', color='y')
    # plt.fill_between(imu['ts'].flatten(), pitch_rate - pitch_rate_stddev, pitch_rate + pitch_rate_stddev, color='g', alpha=0.3)
    # plt.xlabel('Time (s)')
    # plt.ylabel('Angular Velocity (rad/s)')
    # plt.legend()
    # plt.grid()

    # plt.subplot(3, 1, 3)
    # plt.plot(imu['ts'].flatten(), yaw_rate, label='UKF Yaw Rate', linestyle='-', color='r')
    # plt.plot(imu['ts'].flatten(), gyro_calibrated[:, 2], label='Gyro Yaw Rate', linestyle='--', color='m')
    # plt.fill_between(imu['ts'].flatten(), yaw_rate - yaw_rate_stddev, yaw_rate + yaw_rate_stddev, color='r', alpha=0.3)
    # plt.xlabel('Time (s)')
    # plt.ylabel('Angular Velocity (rad/s)')
    # plt.legend()
    # plt.grid()

    # plt.suptitle('Comparison of UKF and Gyroscope Angular Velocities')
    # plt.show()

    # # Plot quaternion standard deviations
    # plt.figure(figsize=(12, 6))
    # plt.subplot(3, 1, 1)
    # plt.plot(imu['ts'].flatten(), roll_stddev, linestyle='-', color='b')
    # plt.xlabel('Time (s)')
    # plt.ylabel('qx')
    # plt.grid()

    # plt.subplot(3, 1, 2)
    # plt.plot(imu['ts'].flatten(), pitch_stddev, linestyle='-', color='g')
    # plt.xlabel('Time (s)')
    # plt.ylabel('qy')
    # plt.grid()

    # plt.subplot(3, 1, 3)
    # plt.plot(imu['ts'].flatten(), yaw_stddev, linestyle='-', color='r')
    # plt.xlabel('Time (s)')
    # plt.ylabel('qz')
    # plt.grid()

    # plt.suptitle('Quaternion Standard Deviations')
    # plt.show()

    # # Plot comparison of quaternion components
    # plt.figure(figsize=(12, 6))
    # plt.subplot(4, 1, 1)
    # plt.plot(imu['ts'].flatten(), mu_q_1, label='UKF', linestyle='-', color='b')
    # plt.plot(vicon['ts'].flatten(), accel_vicon_q[:, 0], label='Vicon', linestyle='--', color='c')
    # plt.fill_between(imu['ts'].flatten(), mu_q_1, mu_q_1, color='b', alpha=0.3)
    # plt.xlabel('Time (s)')
    # plt.ylabel('qw')
    # plt.legend()
    # plt.grid()

    # plt.subplot(4, 1, 2)
    # plt.plot(imu['ts'].flatten(), mu_q_2, label='UKF', linestyle='-', color='b')
    # plt.plot(vicon['ts'].flatten(), accel_vicon_q[:, 1], label='Vicon', linestyle='--', color='c')
    # plt.fill_between(imu['ts'].flatten(), mu_q_2 - roll_stddev, mu_q_2 + roll_stddev, color='b', alpha=0.3)
    # plt.xlabel('Time (s)')
    # plt.ylabel('qx')
    # plt.legend()
    # plt.grid()

    # plt.subplot(4, 1, 3)
    # plt.plot(imu['ts'].flatten(), mu_q_3, label='UKF', linestyle='-', color='b')
    # plt.plot(vicon['ts'].flatten(), accel_vicon_q[:, 2], label='Vicon', linestyle='--', color='c')
    # plt.fill_between(imu['ts'].flatten(), mu_q_3 - pitch_stddev, mu_q_3 + pitch_stddev, color='b', alpha=0.3)
    # plt.xlabel('Time (s)')
    # plt.ylabel('qy')
    # plt.legend()
    # plt.grid()

    # plt.subplot(4, 1, 4)
    # plt.plot(imu['ts'].flatten(), mu_q_4, label='UKF', linestyle='-', color='b')
    # plt.plot(vicon['ts'].flatten(), accel_vicon_q[:, 3], label='Vicon', linestyle='--', color='c')
    # plt.fill_between(imu['ts'].flatten(), mu_q_4 - yaw_stddev, mu_q_4 + yaw_stddev, color='b', alpha=0.3)
    # plt.xlabel('Time (s)')
    # plt.ylabel('qz')
    # plt.legend()
    # plt.grid()

    # plt.suptitle('Comparison of UKF and Vicon Quaternion Components')
    # plt.show()

    return roll, pitch, yaw

def get_vicon_data(imu, vicon):
    accel_vicon_g = np.zeros((vicon['rots'].shape[2], 3))
    accel_vicon_euler = np.zeros((vicon['rots'].shape[2], 3))
    accel_vicon_q = np.zeros(((vicon['rots'].shape[2], 4)))
    gyro_vicon = np.zeros((vicon['rots'].shape[2], 3))

    q = Quaternion()
    for time_step in range(vicon['rots'].shape[2]):
        accel_vicon_g[time_step] = vicon['rots'][:, :, time_step].T @ np.array([0, 0, 9.81])

        q.from_rotm(vicon['rots'][:, :, time_step])
        accel_vicon_euler[time_step] = q.euler_angles()
        accel_vicon_q[time_step] = q.q

        if time_step < vicon['rots'].shape[2] - 1 and time_step < imu['ts'].shape[1] - 1:
            dt = imu['ts'].flatten()[time_step + 1] - imu['ts'].flatten()[time_step]
            R_transition = vicon['rots'][:, :, time_step].T @ vicon['rots'][:, :, time_step + 1]
            theta = math.acos((np.trace(R_transition) - 1) / 2)
            S = 0.5 * (R_transition - R_transition.T)
            gyro_vicon[time_step + 1] = np.array([S[2, 1], S[0, 2], S[1, 0]]) * theta / (np.linalg.norm(np.array([S[2, 1], S[0, 2], S[1, 0]])) * dt)

    gyro_vicon[0] = gyro_vicon[1]

    return accel_vicon_g, accel_vicon_euler, accel_vicon_q, gyro_vicon

# def calibrate(device, imu_array, vicon_array):
def calibrate(device, imu_array):

    # def objective(params):
    #     m, c = params[:3], params[3:]
    #     imu_array_calibrated = m * imu_array + c
    #     error = np.sum((imu_array_calibrated - vicon_array) ** 2)
    #     return error
    
    # if device == 'accelerometer':
    #     initial_guess = np.hstack([37.5 * np.ones(3), 500 * np.ones(3)])
    # elif device == 'gyroscope':
    #     initial_guess = np.hstack([200 * np.ones(3), 350 * np.ones(3)])
    
    # result = minimize(objective, initial_guess, method='SLSQP')
    # m_opt, c_opt = result.x[:3], result.x[3:]
    
    # imu_array_calibrated = m_opt * imu_array + c_opt

    # alpha = 3300 / (1023 * m_opt)
    # beta = - c_opt / m_opt

    if device == 'accelerometer':
        alpha = (np.array([-34.44677645, -34.17173088, 34.13173014]) + np.array([-34.43838996, -34.25932827, 34.47680569]) + np.array([-35.73146374, -36.15084436, 52.52968163])) / 3
        beta = (np.array([511.34703389, 500.46623631, 501.62766756]) + np.array([511.63023293, 500.54252185, 500.78656889]) + np.array([512.00145216, 499.93419966, 449.60541656])) / 3

        alpha = np.array([-34.87221005, -34.8606345, 40.37940582])
        beta = np.array([511.65957299, 500.31431927, 484.006551])
    elif device == 'gyroscope':
        alpha = (np.array([210.73106899, 205.08668474, 346.29439646]) + np.array([211.33733155, 210.51079575, 401.68822925]) + np.array([208.31535503, 203.14484705, 182.81954244])) / 3
        beta = (np.array([373.7822902, 374.69053464, 369.7930328]) + np.array([373.87190176, 375.56916261, 370.53846811]) + np.array([373.60270103, 375.25195164, 369.45550366])) / 3

        alpha = np.array([210.12791852, 206.24744251, 182.81954244])
        beta = np.array([373.75229766, 375.17054963, 369.92900152])

    m_opt = 3300 / (1023 * alpha)
    c_opt = - beta * m_opt
    
    imu_array_calibrated = m_opt * imu_array + c_opt

    # return alpha, beta, imu_array_calibrated
    return imu_array_calibrated

def generate_sigma_points(mu_q, mu_w, sigma):
    n = sigma.shape[0]

    sqrt_n_sigma = np.linalg.cholesky(n * sigma)
    sigma_points_sep = np.hstack((sqrt_n_sigma, -sqrt_n_sigma))

    q = Quaternion()
    sigma_points_q = np.zeros((4, 2 * n))
    sigma_points_w = np.zeros((3, 2 * n))
    for cols in range(2 * n):
        q.from_axis_angle(sigma_points_sep[:3, cols])
        # q.normalize()
        q_mult = mu_q * q
        # q_mult.normalize()
        sigma_points_q[:, cols] = q_mult.q

        sigma_points_w[:, cols] = mu_w + sigma_points_sep[3:, cols]

    sigma_points = np.vstack((sigma_points_q, sigma_points_w))

    return sigma_points

def propagate_process(sigma_points, dt):
    sigma_points_propagated = np.zeros_like(sigma_points)

    _2n = sigma_points.shape[1]
    for cols in range(_2n):
        sigma_points_propagated[4:, cols] = sigma_points[4:, cols]

        q_delta = Quaternion()
        q_delta.from_axis_angle(sigma_points[4:, cols] * dt)
        q_k = Quaternion(sigma_points[0, cols], sigma_points[1:4, cols])
        q_k1 = q_k * q_delta
        # q_k1.normalize()
        sigma_points_propagated[:4, cols] = q_k1.q

    return sigma_points_propagated

def compute_mean_covariance_process(sigma_points_propagated, mu_q):
    q_bar = mu_q
    n = sigma_points_propagated.shape[0] - 1
    E = np.zeros((3, 2 * n))
    e_bar = np.zeros(3)
    e_bar_prev = np.ones(3)

    while abs(np.linalg.norm(e_bar) - np.linalg.norm(e_bar_prev)) > 1e-6:
        e_bar_prev = e_bar

        for cols in range(2 * n):
            q_i = Quaternion(sigma_points_propagated[0, cols], sigma_points_propagated[1:4, cols])
            q_mult = q_i * q_bar.inv()
            # q_mult.normalize()
            E[:, cols] = q_mult.axis_angle()

        e_bar = np.mean(E, axis=1)
        e = Quaternion()
        e.from_axis_angle(e_bar)
        # e.normalize()
        q_bar = e * q_bar
        # q_bar.normalize()

    mu_q = q_bar
    mu_w = np.mean(sigma_points_propagated[4:, :], axis=1)
    mu = np.concatenate((mu_q.q, mu_w)).reshape(-1, 1)

    W = np.zeros((n, 2 * n))
    for cols in range(2 * n):
        q_prop = Quaternion(sigma_points_propagated[0, cols], sigma_points_propagated[1:4, cols])
        q_w = q_prop * mu_q.inv()
        # q_w.normalize()
        W[:3, cols] = q_w.axis_angle()

        W[3:, cols] = sigma_points_propagated[4:, cols] - mu_w

    sigma = W @ W.T / (2 * n)

    return mu_q, mu_w, sigma, W

def propagate_measurement(sigma_points):
    n = sigma_points.shape[0] - 1
    sigma_points_propagated = np.zeros((n, 2 * n))
    g = Quaternion(0.0, [0.0, 0.0, 9.81])
    for cols in range(2 * n):
        q_k = Quaternion(sigma_points[0, cols], sigma_points[1:4, cols])
        g_ = q_k.inv() * g * q_k
        # g_.normalize()
        sigma_points_propagated[:3, cols] = g_.vec()

        sigma_points_propagated[3:, cols] = sigma_points[4:, cols]

    return sigma_points_propagated

def compute_mean_covariance_measurement(sigma_points_propagated, accel_calibrated, gyro_calibrated, Q, mu_q, mu_w, sigma, W):
    n = sigma_points_propagated.shape[0]
    
    y_hat = np.mean(sigma_points_propagated, axis=1).reshape(-1, 1)
    innovation = np.concatenate((accel_calibrated, gyro_calibrated)).reshape(-1, 1) - y_hat

    sigma_yy = Q + (((sigma_points_propagated - y_hat) @ (sigma_points_propagated - y_hat).T) / (2 * n))
    sigma_xy = (W @ (sigma_points_propagated - y_hat).T) / (2 * n)
    
    K = sigma_xy @ np.linalg.inv(sigma_yy)

    mu_add = K @ innovation
    q_add = Quaternion()
    q_add.from_axis_angle(mu_add[:3, 0])
    # q_add.normalize()
    mu_q = mu_q * q_add
    # mu_q.normalize()
    mu_w = mu_w + mu_add[3:, 0]
    mu = np.concatenate((mu_q.q, mu_w)).reshape(-1, 1)

    sigma = sigma - K @ sigma_yy @ K.T

    return mu_q, mu_w, sigma


# if __name__ == '__main__':
#     estimate_rot()