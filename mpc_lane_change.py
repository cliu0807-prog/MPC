import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

# ==============================================================================
# 1. 参数定义 (Parameters)
# ==============================================================================
# --- 仿真参数 ---
DT = 0.05  # 仿真步长 (s)
SIM_TIME = 15.0  # 总仿真时间 (s)

# --- 车辆参数 (根据论文 Table II 精确设置) ---
M = 1270.0      # 车辆质量 (kg)
A = 1.015       # 质心到前轴距离 (m)
B = 1.895       # 质心到后轴距离 (m)
IZ = 1536.7     # 车辆绕Z轴的转动惯量 (kg*m^2)
CF = -63000.0   # 前轮侧偏刚度 (N/rad)
CR = -60000.0   # 后轮侧偏刚度 (N/rad)
VX = 15.0       # 纵向速度 (m/s), (54 km/h)

# --- 状态向量索引 ---
# state = [y_dot, x_dot, phi, phi_dot, Y, X]
# 对应的中文是: [横向速度, 纵向速度, 横摆角, 横摆角速度, 全局Y坐标, 全局X坐标]
STATE_SIZE = 6

# --- 控制器参数 (根据论文 Table II 精确设置) ---
NP = 32  # 预测时域 (Prediction Horizon)
NC = 5   # 控制时域 (Control Horizon)
Q_MPC = np.array([
    [10.0, 0.0],  # Y 误差权重
    [0.0, 5.0]    # phi 误差权重
])
R_MPC = np.array([[0.5]]) # 控制输入 u (delta_f) 的权重
U_MAX = 0.5   # 最大前轮转角约束 (rad), 约28.6度
DU_MAX = 0.1  # 最大前轮转角变化率约束 (rad/s)

# ==============================================================================
# 2. 车辆动力学模型 (Vehicle Dynamics Model)
# ==============================================================================
class VehicleModel:
    """定义了用于仿真的、真实的车辆非线性动力学模型"""
    def __init__(self, initial_state=None):
        if initial_state is None:
            self.state = np.zeros(STATE_SIZE)
        else:
            self.state = np.array(initial_state, dtype=float)

    def update(self, delta_f):
        """根据控制输入(前轮转角 delta_f)更新车辆状态"""
        y_dot, x_dot, phi, phi_dot, Y, X = self.state
        x_dot = VX  # 假设纵向速度恒定

        # --- 动力学方程 (与论文公式4严格对应) ---
        # 横向加速度 y_ddot
        y_ddot = (2 * CF + 2 * CR) / (M * x_dot) * y_dot + \
                 ((2 * A * CF - 2 * B * CR) / (M * x_dot) - x_dot) * phi_dot + \
                 (2 * CF / M) * delta_f

        # 横摆角加速度 phi_ddot
        phi_ddot = (2 * A * CF - 2 * B * CR) / (IZ * x_dot) * y_dot + \
                   (2 * A**2 * CF + 2 * B**2 * CR) / (IZ * x_dot) * phi_dot + \
                   (2 * A * CF / IZ) * delta_f

        # 全局坐标变换
        X_dot = x_dot * np.cos(phi) - y_dot * np.sin(phi)
        Y_dot = x_dot * np.sin(phi) + y_dot * np.cos(phi)

        # 欧拉积分更新状态
        self.state[0] += y_ddot * DT
        # self.state[1] = VX
        self.state[2] += phi_dot * DT
        self.state[3] += phi_ddot * DT
        self.state[4] += Y_dot * DT
        self.state[5] += X_dot * DT

    def get_state(self):
        return self.state

# ==============================================================================
# 3. 参考轨迹生成 (Reference Path Generation)
# ==============================================================================
def generate_reference_path():
    """生成一个车道变换的参考轨迹"""
    lane_width = 3.5  # 车道宽度
    path_length = 200 # 路径总长度
    num_points = int(path_length / (VX * DT))
    
    x_ref = np.linspace(0, path_length, num_points)
    y_ref = np.zeros(num_points)
    
    # 定义车道变换的区间
    start_change = 40
    end_change = 90
    
    mask = (x_ref > start_change) & (x_ref < end_change)
    x_change = x_ref[mask]
    
    # 使用sin函数平滑过渡
    y_ref[mask] = lane_width / 2 * (1 - np.cos(np.pi * (x_change - start_change) / (end_change - start_change)))
    y_ref[x_ref >= end_change] = lane_width
    
    # 计算参考横摆角
    dx = np.diff(x_ref)
    dy = np.diff(y_ref)
    phi_ref = np.arctan2(dy, dx)
    phi_ref = np.append(phi_ref, phi_ref[-1]) # 最后一个点补齐
    
    return x_ref, y_ref, phi_ref

# ==============================================================================
# 4. MPC 控制器 (MPC Controller)
# ==============================================================================
class MPCController:
    """定义了MPC控制器，使用CasADi进行非线性优化"""
    def __init__(self):
        self._setup_solver()

    def _setup_solver(self):
        self.opti = ca.Opti()
        
        # --- 决策变量 ---
        self.X_pred = self.opti.variable(STATE_SIZE, NP + 1) # 状态预测
        self.U_pred = self.opti.variable(1, NP)             # 控制输入预测
        
        # --- 参数 ---
        self.X0 = self.opti.parameter(STATE_SIZE, 1)        # 初始状态
        self.X_ref = self.opti.parameter(2, NP + 1)         # 参考轨迹 [Y_ref, phi_ref]
        self.U_last = self.opti.parameter(1, 1)             # 上一个控制输入

        # --- 代价函数 ---
        cost = 0
        for k in range(NP):
            # 状态误差 [Y_err, phi_err]
            state_err = ca.vertcat(self.X_pred[4, k] - self.X_ref[0, k],
                                   self.X_pred[2, k] - self.X_ref[1, k])
            cost += ca.mtimes([state_err.T, Q_MPC, state_err])
            
            # 控制输入代价
            cost += ca.mtimes([self.U_pred[:, k].T, R_MPC, self.U_pred[:, k]])
            
            # 控制增量代价
            if k > 0:
                du = self.U_pred[:, k] - self.U_pred[:, k-1]
            else:
                du = self.U_pred[:, 0] - self.U_last
            cost += ca.mtimes([du.T, R_MPC * 5, du]) # 增加控制平滑性
            
        self.opti.minimize(cost)

        # --- 约束 ---
        for k in range(NP):
            # 动力学约束
            next_state_pred = self._vehicle_model_casadi(self.X_pred[:, k], self.U_pred[:, k])
            self.opti.subject_to(self.X_pred[:, k+1] == next_state_pred)
            
        # 初始状态约束
        self.opti.subject_to(self.X_pred[:, 0] == self.X0)
        
        # 控制量约束
        self.opti.subject_to(self.opti.bounded(-U_MAX, self.U_pred, U_MAX))

        # --- 设置求解器 ---
        opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.sb': 'yes'}
        self.opti.solver('ipopt', opts)

    def _vehicle_model_casadi(self, state, u):
        """MPC内部使用的车辆模型，必须与仿真模型一致"""
        y_dot, x_dot, phi, phi_dot, Y, X = state[0], VX, state[2], state[3], state[4], state[5]
        delta_f = u[0]

        y_ddot = (2 * CF + 2 * CR) / (M * x_dot) * y_dot + \
                 ((2 * A * CF - 2 * B * CR) / (M * x_dot) - x_dot) * phi_dot + \
                 (2 * CF / M) * delta_f
        
        phi_ddot = (2 * A * CF - 2 * B * CR) / (IZ * x_dot) * y_dot + \
                   (2 * A**2 * CF + 2 * B**2 * CR) / (IZ * x_dot) * phi_dot + \
                   (2 * A * CF / IZ) * delta_f

        X_dot = x_dot * ca.cos(phi) - y_dot * ca.sin(phi)
        Y_dot = x_dot * ca.sin(phi) + y_dot * ca.cos(phi)
        
        next_state = ca.vertcat(
            state[0] + y_ddot * DT,
            VX,
            state[2] + phi_dot * DT,
            state[3] + phi_ddot * DT,
            state[4] + Y_dot * DT,
            state[5] + X_dot * DT
        )
        return next_state

    # def solve(self, current_state, ref_trajectory, last_control):
    #     """求解MPC"""
    #     self.opti.set_value(self.X0, current_state)
    #     self.opti.set_value(self.X_ref, ref_trajectory)
    #     self.opti.set_value(self.U_last, last_control)
        
    #     try:
    #         sol = self.opti.solve()
    #         return sol.value(self.U_pred)[0, 0]
    #     except:
    #         print("MPC 求解失败，使用上一个控制量")
    #         return last_control
    def solve(self, current_state, ref_trajectory, last_control):
        # ...
        try:
            sol = self.opti.solve()
            return sol.value(self.U_pred)[0, 0]
        except Exception as e: # 捕获并打印具体的异常信息
            print(f"MPC 求解失败，错误信息: {e}") # 打印详细错误
            return last_control

# ==============================================================================
# 5. 主仿真循环 (Main Simulation Loop)
# ==============================================================================
def main():
    print("开始基于MPC的自动驾驶路径跟踪仿真...")
    
    # --- 初始化 ---
    initial_state = [0, VX, 0, 0, 0.2, 0] # Y方向有0.2m的初始偏移
    vehicle = VehicleModel(initial_state)
    mpc = MPCController()
    x_ref, y_ref, phi_ref = generate_reference_path()
    
    # --- 数据记录 ---
    history = {
        't': [0], 'X': [initial_state[5]], 'Y': [initial_state[4]],
        'phi': [initial_state[2]], 'delta_f': [0],
        'y_error': [], 'phi_error': []
    }
    
    last_delta_f = 0
    time_steps = int(SIM_TIME / DT)

    for i in range(time_steps):
        current_state = vehicle.get_state()
        t = (i + 1) * DT

        # --- 寻找参考点并构建未来参考轨迹 ---
        # 1. 找到离车辆当前位置最近的参考点索引
        dx = x_ref - current_state[5]
        dy = y_ref - current_state[4]
        distances = np.hypot(dx, dy)
        current_idx = np.argmin(distances)
        
        # 2. 构建未来 NP+1 步的参考轨迹
        ref_traj_for_mpc = np.zeros((2, NP + 1))
        for j in range(NP + 1):
            idx = min(current_idx + j, len(x_ref) - 1)
            ref_traj_for_mpc[0, j] = y_ref[idx]
            ref_traj_for_mpc[1, j] = phi_ref[idx]

        # --- MPC 求解 ---
        delta_f = mpc.solve(current_state, ref_traj_for_mpc, last_delta_f)
        
        # --- 更新车辆状态 ---
        vehicle.update(delta_f)
        
        # --- 记录数据 ---
        updated_state = vehicle.get_state()
        history['t'].append(t)
        history['X'].append(updated_state[5])
        history['Y'].append(updated_state[4])
        history['phi'].append(updated_state[2])
        history['delta_f'].append(delta_f)
        
        # 计算误差
        history['y_error'].append(updated_state[4] - y_ref[current_idx])
        history['phi_error'].append(updated_state[2] - phi_ref[current_idx])
        
        last_delta_f = delta_f
        
        if (i + 1) % 20 == 0:
            print(f"Time: {t:.2f}s, X: {updated_state[5]:.2f}m, Y: {updated_state[4]:.2f}m, "
                  f"Y_err: {history['y_error'][-1]:.3f}m, Steer: {np.rad2deg(delta_f):.2f}deg")

    print("仿真结束.")
    
    # --- 结果可视化 ---
    plot_results(history, x_ref, y_ref)

# ==============================================================================
# 6. 结果可视化 (Visualization)
# ==============================================================================
def plot_results(history, x_ref, y_ref):
    plt.style.use('seaborn-v0_8-darkgrid')
    fig = plt.figure(figsize=(14, 10))
    
    # 路径跟踪效果
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(x_ref, y_ref, 'r--', label='Reference Path')
    ax1.plot(history['X'], history['Y'], 'b-', label='Actual Path')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('Path Tracking Performance')
    ax1.legend()
    ax1.axis('equal')

    # 横向误差
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(history['t'][1:], history['y_error'], label='Lateral Error')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Lateral Error (m)')
    ax2.set_title('Lateral Tracking Error')
    ax2.legend()

    # 横摆角
    ax3 = fig.add_subplot(2, 2, 3)
    ref_phi_at_t = np.interp(history['X'], x_ref, np.rad2deg(generate_reference_path()[2]))
    ax3.plot(history['t'], np.rad2deg(history['phi']), label='Actual Yaw Angle')
    ax3.plot(history['t'], ref_phi_at_t, 'r--', label='Reference Yaw Angle')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Yaw Angle (degrees)')
    ax3.set_title('Yaw Angle Tracking')
    ax3.legend()

    # 控制输入：前轮转角
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(history['t'], np.rad2deg(history['delta_f']), label='Steering Angle')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Steering Angle (degrees)')
    ax4.set_title('Control Input (Steering)')
    ax4.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()