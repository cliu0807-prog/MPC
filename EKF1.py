import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

# ==============================================================================
# 1. 参数定义
# ==============================================================================
DT = 0.05; SIM_TIME = 20.0 # 延长仿真时间以观察攻击效果
M = 1270.0; A_PARAM = 1.015; B_PARAM = 1.895; IZ = 1536.7
CF = -63000.0; CR = -60000.0; VX = 15.0
STATE_SIZE = 6; CONTROL_SIZE = 1

Q_EKF = np.diag([0.01, 1e-9, 0.001, 0.01, 0.01, 0.01])
R_GPS = np.diag([0.5**2, 0.5**2]); P0 = np.eye(STATE_SIZE) * 0.1

NP = 32; NC = 5
Q_MPC = np.diag([10.0, 1.0]); R_MPC_U = np.diag([2.0]); R_MPC_DU = np.diag([50.0]); P_MPC = Q_MPC * 10

U_MAX = 0.5; U_MIN = -0.5; DU_MAX = 0.1; DU_MIN = -0.1

# ==============================================================================
# 2. 网络攻击模型 (Cyber Attack Models)
# ==============================================================================
def fdia_attack(true_measurement, time, start_time=5.0, attack_magnitude=2.0):
    """
    虚假数据注入攻击 (FDIA)
    在Y坐标上注入一个随时间增长的斜坡信号。
    """
    attacked_measurement = np.copy(true_measurement)
    if time >= start_time:
        # 论文中提到bk是ramp signal, 这里模拟一个线性增长的偏移
        offset = attack_magnitude * (time - start_time)
        attacked_measurement[0] += offset # 在 Y 坐标 (索引0) 上注入攻击
    return attacked_measurement

def dos_attack(new_measurement, last_valid_measurement, time, start_time=10.0):
    """
    拒绝服务攻击 (DoS Attack)
    阻止新数据更新，持续返回上一个有效数据。
    """
    if time >= start_time:
        return last_valid_measurement # 返回旧数据
    else:
        return new_measurement # 正常返回新数据

# ... (vehicle_dynamics, VehicleModel, EKF, MPC 等类和函数保持不变) ...
def vehicle_dynamics(state, u):
    is_casadi = isinstance(state, (ca.SX, ca.MX)); epsilon = 1e-9
    if is_casadi:
        cos, sin = ca.cos, ca.sin
        y_dot, x_dot, phi, phi_dot = state[0], state[1], state[2], state[3]
        delta_f = u[0] if u.shape[0] > 0 else u
    else:
        cos, sin = np.cos, np.sin; y_dot, x_dot, phi, phi_dot, _, _ = state; delta_f = u
    x_dot_safe = x_dot + epsilon
    y_ddot = (2*CF+2*CR)/(M*x_dot_safe)*y_dot + ((2*A_PARAM*CF-2*B_PARAM*CR)/(M*x_dot_safe)-x_dot)*phi_dot + (2*CF/M)*delta_f
    phi_ddot = (2*A_PARAM*CF-2*B_PARAM*CR)/(IZ*x_dot_safe)*y_dot + (2*A_PARAM**2*CF+2*B_PARAM**2*CR)/(IZ*x_dot_safe)*phi_dot + (2*A_PARAM*CF/IZ)*delta_f
    Y_dot = x_dot*sin(phi) + y_dot*cos(phi); X_dot = x_dot*cos(phi) - y_dot*sin(phi)
    return [y_ddot, 0, phi_dot, phi_ddot, Y_dot, X_dot]

class VehicleModel:
    def __init__(self, initial_state=None):
        self.state = np.array(initial_state, dtype=float) if initial_state is not None else np.zeros(STATE_SIZE)
    def update(self, delta_f):
        derivs = vehicle_dynamics(self.state, delta_f); self.state += np.array(derivs) * DT; self.state[1] = VX
    def get_state(self): return self.state

def get_gps_measurement(true_state):
    noise = np.random.randn(2) * np.sqrt(np.diag(R_GPS)); return np.array([true_state[4] + noise[0], true_state[5] + noise[1]])

class ExtendedKalmanFilter:
    def __init__(self, initial_state):
        self.x_est = np.array(initial_state, dtype=float); self.P_est = P0
    def predict(self, u, dt):
        derivs = vehicle_dynamics(self.x_est, u); self.x_est += np.array(derivs) * dt; self.x_est[1] = VX
        y_dot, x_dot, phi, _, _, _ = self.x_est; F = np.zeros((STATE_SIZE, STATE_SIZE)); x_dot_safe = x_dot + 1e-9
        F[0,0]=(2*CF+2*CR)/(M*x_dot_safe); F[0,3]=(2*A_PARAM*CF-2*B_PARAM*CR)/(M*x_dot_safe)-x_dot
        F[2,3]=1.0; F[3,0]=(2*A_PARAM*CF-2*B_PARAM*CR)/(IZ*x_dot_safe); F[3,3]=(2*A_PARAM**2*CF+2*B_PARAM**2*CR)/(IZ*x_dot_safe)
        F[4,0]=np.cos(phi); F[4,2]=x_dot*np.cos(phi)-y_dot*np.sin(phi); F[5,0]=-np.sin(phi); F[5,2]=-x_dot*np.sin(phi)-y_dot*np.cos(phi)
        A_matrix = np.eye(STATE_SIZE) + F * dt; self.P_est = A_matrix @ self.P_est @ A_matrix.T + Q_EKF
    def update_gps(self, z_gps):
        H_matrix = np.zeros((2, STATE_SIZE)); H_matrix[0, 4] = 1; H_matrix[1, 5] = 1
        S = H_matrix @ self.P_est @ H_matrix.T + R_GPS; K = self.P_est @ H_matrix.T @ np.linalg.inv(S)
        z_pred = np.array([self.x_est[4], self.x_est[5]]); y = z_gps - z_pred
        self.x_est = self.x_est + K @ y; self.P_est = (np.eye(STATE_SIZE) - K @ H_matrix) @ self.P_est

class MPCController:
    def __init__(self):
        self.opti = ca.Opti()
        self.dU = self.opti.variable(CONTROL_SIZE, NP); self.X = self.opti.variable(STATE_SIZE, NP + 1); self.U = self.opti.variable(CONTROL_SIZE, NP)
        self.X0 = self.opti.parameter(STATE_SIZE, 1); self.U_last = self.opti.parameter(CONTROL_SIZE, 1); self.ref_traj = self.opti.parameter(2, NP + 1)
        cost = 0
        for k in range(NP-1):
            state_err = ca.vertcat(self.X[4, k+1] - self.ref_traj[0, k+1], self.X[2, k+1] - self.ref_traj[1, k+1])
            cost += ca.mtimes([state_err.T, Q_MPC, state_err])
        for k in range(NC):
            cost += ca.mtimes([self.dU[:, k].T, R_MPC_DU, self.dU[:, k]])
        terminal_state_err = ca.vertcat(self.X[4, NP] - self.ref_traj[0, NP], self.X[2, NP] - self.ref_traj[1, NP])
        cost += ca.mtimes([terminal_state_err.T, P_MPC, terminal_state_err])
        self.opti.minimize(cost)
        self.opti.subject_to(self.X[:, 0] == self.X0)
        for k in range(NP):
            next_state = self._vehicle_model_casadi(self.X[:, k], self.U[:, k]); self.opti.subject_to(self.X[:, k+1] == next_state)
            if k == 0: self.opti.subject_to(self.U[:, k] == self.U_last + self.dU[:, k])
            else: self.opti.subject_to(self.U[:, k] == self.U[:, k-1] + self.dU[:, k])
            if k >= NC: self.opti.subject_to(self.dU[:, k] == 0)
        self.opti.subject_to(self.opti.bounded(U_MIN, self.U, U_MAX)); self.opti.subject_to(self.opti.bounded(DU_MIN, self.dU, DU_MAX))
        opts = {'ipopt': {'max_iter': 500, 'print_level': 0, 'sb': 'yes'}, 'print_time': False}; self.opti.solver('ipopt', opts)
    def _vehicle_model_casadi(self, state, u):
        derivs = vehicle_dynamics(state, u); next_state = state + ca.vertcat(*derivs) * DT; next_state[1] = VX; return next_state
    def solve(self, current_state, u_last, ref_trajectory):
        self.opti.set_value(self.X0, np.array(current_state).reshape(-1, 1)); self.opti.set_value(self.U_last, np.array([u_last]).reshape(-1, 1)); self.opti.set_value(self.ref_traj, ref_trajectory)
        try:
            sol = self.opti.solve(); dU_res = sol.value(self.dU); return dU_res[0] if dU_res.ndim==1 else dU_res[0,0]
        except: return 0.0

def generate_reference_path(lane_width=6.0):
    path_length = 250; num_points = int(path_length / (VX * DT)) + NP * 2
    x_ref = np.linspace(0, path_length, num_points); y_ref = np.zeros(num_points); start_change = 40; end_change = 90
    mask = (x_ref > start_change) & (x_ref < end_change); x_change = x_ref[mask]
    y_ref[mask] = lane_width / 2 * (1 - np.cos(np.pi * (x_change - start_change) / (end_change - start_change)))
    y_ref[x_ref >= end_change] = lane_width; dx = np.diff(x_ref); dy = np.diff(y_ref)
    phi_ref = np.arctan2(dy, dx); phi_ref = np.append(phi_ref, phi_ref[-1]); return x_ref, y_ref, phi_ref

def plot_results(history, x_ref, y_ref):
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    axs[0, 0].plot(x_ref, y_ref, 'k--', label='Reference Path'); axs[0, 0].plot(history['true_X'], history['true_Y'], 'r-', label='True Path')
    axs[0, 0].plot(history['attacked_Y_data'], history['attacked_X_data'], 'x', color='orange', markersize=4, label='Attacked GPS Data')
    axs[0, 0].set_xlabel('X (m)'); axs[0, 0].set_ylabel('Y (m)'); axs[0, 0].set_title('Path Tracking'); axs[0, 0].legend(); axs[0, 0].axis('equal')
    time_axis = np.array(history['t'][1:])
    ref_y_at_t = np.interp(np.array(history['true_X']), x_ref, y_ref)
    axs[1, 0].plot(history['t'], np.array(history['true_Y']) - ref_y_at_t, label='Lateral Error'); axs[1, 0].set_xlabel('Time (s)'); axs[1, 0].set_ylabel('Error (m)')
    axs[1, 0].set_title('Path Tracking Error'); axs[1, 0].legend(); axs[1, 0].grid(True)
    axs[1, 1].plot(history['t'], np.rad2deg(history['u']), label='Steering Angle'); axs[1, 1].set_xlabel('Time (s)'); axs[1, 1].set_ylabel('Angle (degrees)')
    axs[1, 1].set_title('Control Input'); axs[1, 1].legend(); axs[1, 1].grid(True)
    plt.tight_layout(); plt.show()
    
# ==============================================================================
# 6. 主循环 (已注入攻击)
# ==============================================================================
def main():
    # --- 选择攻击场景 ---
    # 'none': 无攻击
    # 'fdia': 虚假数据注入攻击
    # 'dos': 拒绝服务攻击
    attack_scenario = 'fdia' 
    
    print(f"开始仿真... 攻击场景: {attack_scenario}")
    initial_state = [0, VX, 0, 0, 0.2, 0]; vehicle = VehicleModel(initial_state); mpc = MPCController(); ekf = ExtendedKalmanFilter(initial_state)
    x_ref, y_ref, phi_ref = generate_reference_path()
    
    history = {'t': [0], 'true_X': [initial_state[5]], 'true_Y': [initial_state[4]], 
               'est_X': [initial_state[5]], 'est_Y': [initial_state[4]], 'u': [0],
               'attacked_X_data': [], 'attacked_Y_data': []}
    
    u_k = 0.0
    last_valid_gps = get_gps_measurement(vehicle.get_state())

    for i in range(int(SIM_TIME / DT)):
        t = (i + 1) * DT; current_state_est = ekf.x_est
        
        dx = x_ref - current_state_est[5]; dy = y_ref - current_state_est[4]; current_idx = np.argmin(np.hypot(dx, dy))
        ref_traj_for_mpc = np.zeros((2, NP + 1))
        for j in range(NP + 1):
            idx = min(current_idx + j, len(x_ref) - 1)
            ref_traj_for_mpc[0, j] = y_ref[idx]; ref_traj_for_mpc[1, j] = phi_ref[idx]
        
        delta_u = mpc.solve(current_state_est, u_k, ref_traj_for_mpc); u_k += delta_u; u_k = np.clip(u_k, U_MIN, U_MAX)
        
        vehicle.update(u_k); 
        
        # --- EKF 预测与更新 ---
        ekf.predict(u_k, DT); 
        
        # 1. 获取"干净"的GPS测量
        clean_gps_meas = get_gps_measurement(vehicle.get_state())

        # 2. 根据场景注入攻击
        attacked_gps_meas = clean_gps_meas
        if attack_scenario == 'fdia':
            attacked_gps_meas = fdia_attack(clean_gps_meas, t, start_time=5.0, attack_magnitude=0.5)
        elif attack_scenario == 'dos':
            attacked_gps_meas = dos_attack(clean_gps_meas, last_valid_gps, t, start_time=5.0)
        
        # 3. 更新 last_valid_gps (仅在DoS攻击前有效)
        if t < 5.0: # 假设攻击从5秒开始
            last_valid_gps = clean_gps_meas

        # 4. EKF 使用被污染的数据进行更新
        ekf.update_gps(attacked_gps_meas)
        
        # --- 记录数据 ---
        true_state = vehicle.get_state()
        history['t'].append(t); history['true_X'].append(true_state[5]); history['true_Y'].append(true_state[4])
        history['est_X'].append(ekf.x_est[5]); history['est_Y'].append(ekf.x_est[4]); history['u'].append(u_k)
        history['attacked_Y_data'].append(attacked_gps_meas[0]); history['attacked_X_data'].append(attacked_gps_meas[1])
        
        if (i + 1) % 20 == 0:
            ref_y_now = np.interp(true_state[5], x_ref, y_ref)
            print(f"Time: {t:.2f}s, Y_err: {true_state[4]-ref_y_now:.2f}m, Steer: {np.rad2deg(u_k):.2f}deg")

    print("仿真结束."); plot_results(history, x_ref, y_ref)

if __name__ == "__main__":
    main()