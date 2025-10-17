import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

# ... (参数部分保持不变) ...
DT = 0.05
SIM_TIME = 15.0
M = 1270.0
A = 1.015
B = 1.895
IZ = 1536.7
CF = -63000.0
CR = -60000.0
# VX = 15.0
VX = 56.0
STATE_SIZE = 6
NP = 32
Q_MPC = np.array([[10.0, 0.0], [0.0, 5.0]])
R_MPC = np.array([[0.5]])
U_MAX = 0.5
DU_MAX = 0.1


class VehicleModel:
    def __init__(self, initial_state=None):
        if initial_state is None:
            self.state = np.zeros(STATE_SIZE)
        else:
            self.state = np.array(initial_state, dtype=float)

    def update(self, delta_f):
        y_dot, x_dot, phi, phi_dot, Y, X = self.state
        x_dot = VX

        alpha_f = delta_f - (y_dot + A * phi_dot) / x_dot
        alpha_r = -(y_dot - B * phi_dot) / x_dot
        
        Fyf = CF * alpha_f
        Fyr = CR * alpha_r
        
        y_ddot = (Fyf + Fyr) / M - x_dot * phi_dot
        phi_ddot = (A * Fyf - B * Fyr) / IZ

        X_dot = x_dot * np.cos(phi) - y_dot * np.sin(phi)
        Y_dot = x_dot * np.sin(phi) + y_dot * np.cos(phi)

        self.state[0] += y_ddot * DT
        self.state[1] = VX
        self.state[2] += phi_dot * DT
        self.state[3] += phi_ddot * DT
        self.state[4] += Y_dot * DT
        self.state[5] += X_dot * DT

    def get_state(self):
        return self.state

def generate_reference_path():
    lane_width = 3.5
    path_length = 200
    num_points = int(path_length / (VX * DT)) + NP * 2 # 增加路径点防止索引越界
    x_ref = np.linspace(0, path_length, num_points)
    y_ref = np.zeros(num_points)
    start_change = 40
    end_change = 90
    mask = (x_ref > start_change) & (x_ref < end_change)
    x_change = x_ref[mask]
    y_ref[mask] = lane_width / 2 * (1 - np.cos(np.pi * (x_change - start_change) / (end_change - start_change)))
    y_ref[x_ref >= end_change] = lane_width
    dx = np.diff(x_ref)
    dy = np.diff(y_ref)
    phi_ref = np.arctan2(dy, dx)
    phi_ref = np.append(phi_ref, phi_ref[-1])
    return x_ref, y_ref, phi_ref

class MPCController:
    def __init__(self):
        self._setup_solver()

    def _setup_solver(self):
        self.opti = ca.Opti()
        self.X_pred = self.opti.variable(STATE_SIZE, NP + 1)
        self.U_pred = self.opti.variable(1, NP)
        self.X0 = self.opti.parameter(STATE_SIZE, 1)
        self.X_ref = self.opti.parameter(2, NP + 1)
        self.U_last = self.opti.parameter(1, 1)

        cost = 0
        for k in range(NP):
            state_err = ca.vertcat(self.X_pred[4, k] - self.X_ref[0, k], self.X_pred[2, k] - self.X_ref[1, k])
            cost += ca.mtimes([state_err.T, Q_MPC, state_err])
            cost += ca.mtimes([self.U_pred[:, k].T, R_MPC, self.U_pred[:, k]])
            if k > 0:
                du = self.U_pred[:, k] - self.U_pred[:, k-1]
            else:
                du = self.U_pred[:, 0] - self.U_last
            cost += ca.mtimes([du.T, R_MPC * 5, du])

        self.opti.minimize(cost)

        for k in range(NP):
            next_state_pred = self._vehicle_model_casadi(self.X_pred[:, k], self.U_pred[:, k])
            self.opti.subject_to(self.X_pred[:, k+1] == next_state_pred)
            
        self.opti.subject_to(self.X_pred[:, 0] == self.X0)
        self.opti.subject_to(self.opti.bounded(-U_MAX, self.U_pred, U_MAX))

        opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.sb': 'yes'}
        self.opti.solver('ipopt', opts)

    def _vehicle_model_casadi(self, state, u):
        y_dot, x_dot, phi, phi_dot = state[0], VX, state[2], state[3]
        delta_f = u[0]
        
        alpha_f = delta_f - (y_dot + A * phi_dot) / x_dot
        alpha_r = -(y_dot - B * phi_dot) / x_dot
        Fyf = CF * alpha_f
        Fyr = CR * alpha_r
        y_ddot = (Fyf + Fyr) / M - x_dot * phi_dot
        phi_ddot = (A * Fyf - B * Fyr) / IZ

        X_dot = x_dot * ca.cos(phi) - y_dot * ca.sin(phi)
        Y_dot = x_dot * ca.sin(phi) + y_dot * ca.cos(phi)
        
        next_state = ca.vertcat(
            state[0] + y_ddot * DT, VX, state[2] + phi_dot * DT,
            state[3] + phi_ddot * DT, state[4] + Y_dot * DT, state[5] + X_dot * DT
        )
        return next_state

    def solve(self, current_state, ref_trajectory, last_control):
        # 确保传入的都是 NumPy 数组
        current_state = np.array(current_state)
        last_control = np.array([last_control]) # 确保是数组

        self.opti.set_value(self.X0, current_state.reshape(-1, 1))
        self.opti.set_value(self.X_ref, ref_trajectory)
        self.opti.set_value(self.U_last, last_control)
        
        try:
            sol = self.opti.solve()
            # 获取结果并确保它是一个标量
            u_res = sol.value(self.U_pred)
            return u_res[0, 0] if u_res.ndim > 1 else u_res[0]
        except Exception as e:
            print(f"MPC 求解失败，错误信息: {e}")
            # 失败时返回上一个控制量 (确保是标量)
            return last_control.item()

def main():
    print("开始基于MPC的自动驾驶路径跟踪仿真...")
    initial_state = [0, VX, 0, 0, 0.2, 0]
    vehicle = VehicleModel(initial_state)
    mpc = MPCController()
    x_ref, y_ref, phi_ref = generate_reference_path()
    
    history = {'t': [0], 'X': [initial_state[5]], 'Y': [initial_state[4]], 'phi': [initial_state[2]],
               'delta_f': [0], 'y_error': [], 'phi_error': []}
    
    last_delta_f = 0.0 # 确保初始值是浮点数标量
    time_steps = int(SIM_TIME / DT)

    for i in range(time_steps):
        current_state = vehicle.get_state()
        t = (i + 1) * DT

        if np.isnan(current_state).any() or np.isinf(current_state).any():
            print(f"在时间 {t:.2f}s, 车辆状态发散，仿真终止。")
            break

        dx = x_ref - current_state[5]
        dy = y_ref - current_state[4]
        current_idx = np.argmin(np.hypot(dx, dy))
        
        ref_traj_for_mpc = np.zeros((2, NP + 1))
        for j in range(NP + 1):
            idx = min(current_idx + j, len(x_ref) - 1)
            ref_traj_for_mpc[0, j] = y_ref[idx]
            ref_traj_for_mpc[1, j] = phi_ref[idx]

        delta_f = mpc.solve(current_state, ref_traj_for_mpc, last_delta_f)
        vehicle.update(delta_f)
        
        updated_state = vehicle.get_state()
        history['t'].append(t)
        history['X'].append(updated_state[5])
        history['Y'].append(updated_state[4])
        history['phi'].append(updated_state[2])
        history['delta_f'].append(delta_f)
        history['y_error'].append(updated_state[4] - y_ref[current_idx])
        history['phi_error'].append(updated_state[2] - phi_ref[current_idx])
        
        last_delta_f = delta_f
        
        if (i + 1) % 20 == 0:
            print(f"Time: {t:.2f}s, X: {updated_state[5]:.2f}m, Y: {updated_state[4]:.2f}m, "
                  f"Y_err: {history['y_error'][-1]:.3f}m, Steer: {np.rad2deg(delta_f):.2f}deg")

    print("仿真结束.")
    plot_results(history, x_ref, y_ref)

# def plot_results(history, x_ref, y_ref):
#     # 可视化代码保持不变...
#     plt.style.use('seaborn-v0_8-darkgrid')
#     fig = plt.figure(figsize=(14, 10))
#     ax1 = fig.add_subplot(2, 2, 1)
#     ax1.plot(x_ref, y_ref, 'r--', label='Reference Path')
#     ax1.plot(history['X'], history['Y'], 'b-', label='Actual Path')
#     ax1.set_xlabel('X (m)'); ax1.set_ylabel('Y (m)')
#     ax1.set_title('Path Tracking Performance'); ax1.legend(); ax1.axis('equal')

#     ax2 = fig.add_subplot(2, 2, 2)
#     ax2.plot(history['t'][1:], history['y_error'], label='Lateral Error')
#     ax2.set_xlabel('Time (s)'); ax2.set_ylabel('Lateral Error (m)')
#     ax2.set_title('Lateral Tracking Error'); ax2.legend()

#     ax3 = fig.add_subplot(2, 2, 3)
#     ref_phi_at_t = np.interp(history['X'], x_ref, np.rad2deg(generate_reference_path()[2]))
#     ax3.plot(history['t'], np.rad2deg(history['phi']), label='Actual Yaw Angle')
#     ax3.plot(history['t'], ref_phi_at_t, 'r--', label='Reference Yaw Angle')
#     ax3.set_xlabel('Time (s)'); ax_3.set_ylabel('Yaw Angle (degrees)')
#     ax3.set_title('Yaw Angle Tracking'); ax3.legend()

#     ax4 = fig.add_subplot(2, 2, 4)
#     ax4.plot(history['t'], np.rad2deg(history['delta_f']), label='Steering Angle')
#     ax4.set_xlabel('Time (s)'); ax4.set_ylabel('Steering Angle (degrees)')
#     ax4.set_title('Control Input (Steering)'); ax4.legend()
    
#     plt.tight_layout(); plt.show()
# ==============================================================================
# 6. 结果可视化 (Visualization) - 已修正
# ==============================================================================
def plot_results(history, x_ref, y_ref):
    plt.style.use('seaborn-v0_8-darkgrid')
    fig = plt.figure(figsize=(14, 10))
    
    # 路径跟踪效果
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(x_ref, y_ref, 'r--', label='Reference Path')
    ax1.plot(history['X'], history['Y'], 'b-', label='Actual Path')
    ax1.set_xlabel('X (m)'); ax1.set_ylabel('Y (m)')
    ax1.set_title('Path Tracking Performance'); ax1.legend(); ax1.axis('equal')

    # 横向误差
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(history['t'][1:], history['y_error'], label='Lateral Error')
    ax2.set_xlabel('Time (s)'); ax2.set_ylabel('Lateral Error (m)')
    ax2.set_title('Lateral Tracking Error'); ax2.legend()

    # 横摆角
    ax3 = fig.add_subplot(2, 2, 3)
    ref_phi_at_t = np.interp(history['X'], x_ref, np.rad2deg(generate_reference_path()[2]))
    ax3.plot(history['t'], np.rad2deg(history['phi']), label='Actual Yaw Angle')
    ax3.plot(history['t'], ref_phi_at_t, 'r--', label='Reference Yaw Angle')
    # --- 修正下面这一行 ---
    ax3.set_xlabel('Time (s)'); ax3.set_ylabel('Yaw Angle (degrees)') # <-- 修正了 ax_3 为 ax3
    ax3.set_title('Yaw Angle Tracking'); ax3.legend()

    # 控制输入：前轮转角
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(history['t'], np.rad2deg(history['delta_f']), label='Steering Angle')
    ax4.set_xlabel('Time (s)'); ax4.set_ylabel('Steering Angle (degrees)')
    ax4.set_title('Control Input (Steering)'); ax4.legend()
    
    plt.tight_layout()
    plt.show()
if __name__ == "__main__":
    main()