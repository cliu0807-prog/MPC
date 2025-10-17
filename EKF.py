import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
import scipy.linalg

# ==============================================================================
# 1. 参数定义
# ==============================================================================
DT = 0.05
SIM_TIME = 15.0
# 车辆参数 (论文Table II)
M = 1270.0; A_PARAM = 1.015; B_PARAM = 1.895; IZ = 1536.7
CF = -63000.0; CR = -60000.0; VX = 15.0
# 状态向量: xi = [y_dot, x_dot, phi, phi_dot, Y, X]
STATE_SIZE = 6
# 控制量: u = [delta_f]
CONTROL_SIZE = 1

# --- EKF 参数 (论文公式11) ---
Q1 = np.eye(STATE_SIZE) * 0.005
R1 = np.eye(2) * 0.005
P10 = np.eye(STATE_SIZE)

# --- MPC 参数 (论文Table II) ---
NP = 32
NC = 5
# 权重 (需要调试)
Q_MPC = np.diag([1.0, 10.0]) # 对应 phi, Y 的权重
R_MPC = np.diag([0.5])      # 对应 Δu 的权重
P_MPC = Q_MPC * 10          # 终端权重

# --- 约束 ---
U_MAX = 0.5; U_MIN = -0.5
DU_MAX = 0.1; DU_MIN = -0.1

# ==============================================================================
# 2. 车辆/传感器模型
# ==============================================================================
class VehicleModel:
    # (这个“真实世界”模型保持不变)
    def __init__(self, initial_state=None):
        if initial_state is None: self.state = np.zeros(STATE_SIZE)
        else: self.state = np.array(initial_state, dtype=float)
    def update(self, delta_f):
        y_dot, x_dot, phi, phi_dot, Y, X = self.state; x_dot = VX
        if abs(x_dot) < 1e-6: x_dot = 1e-6
        alpha_f = delta_f - (y_dot + A_PARAM * phi_dot) / x_dot; alpha_r = -(y_dot - B_PARAM * phi_dot) / x_dot
        Fyf = CF * alpha_f; Fyr = CR * alpha_r
        y_ddot = (Fyf + Fyr) / M - x_dot * phi_dot; phi_ddot = (A_PARAM * Fyf - B_PARAM * Fyr) / IZ
        X_dot = x_dot * np.cos(phi) - y_dot * np.sin(phi); Y_dot = x_dot * np.sin(phi) + y_dot * np.cos(phi)
        self.state[0] += y_ddot * DT; self.state[1] = VX; self.state[2] += phi_dot * DT
        self.state[3] += phi_ddot * DT; self.state[4] += Y_dot * DT; self.state[5] += X_dot * DT
    def get_state(self): return self.state
    def get_accelerations(self, delta_f): # 用于模拟IMU
        y_dot, x_dot, phi, phi_dot, Y, X = self.state; x_dot = VX
        if abs(x_dot) < 1e-6: x_dot = 1e-6
        alpha_f = delta_f - (y_dot + A_PARAM * phi_dot) / x_dot; alpha_r = -(y_dot - B_PARAM * phi_dot) / x_dot
        Fyf = CF * alpha_f; Fyr = CR * alpha_r
        y_ddot = (Fyf + Fyr) / M - x_dot * phi_dot; x_ddot = 0;
        return x_ddot, y_ddot

def get_gps_measurement(true_state):
    noise = np.random.randn(2) * np.sqrt(np.diag(R1))
    return np.array([true_state[4] + noise[0], true_state[5] + noise[1]]) # [Y, X]

def get_imu_measurement(vehicle, u):
    x_ddot_true, y_ddot_true = vehicle.get_accelerations(u)
    phi_dot_true = vehicle.get_state()[3]
    # 假设IMU噪声
    x_ddot_meas = x_ddot_true + np.random.randn() * 0.1
    y_ddot_meas = y_ddot_true + np.random.randn() * 0.1
    phi_dot_meas = phi_dot_true + np.random.randn() * 0.01
    return x_ddot_meas, y_ddot_meas, phi_dot_meas

# ==============================================================================
# 3. 严格对齐论文的 EKF
# ==============================================================================
class ExtendedKalmanFilter:
    def __init__(self, initial_state):
        self.x_est = np.array(initial_state, dtype=float)
        self.P_est = P10

    def calculate_A1_matrix(self, state, u):
        # 严格按照论文公式(13)后的b_i计算雅可比矩阵
        y_d, x_d, phi, phi_d, Y, X = state
        delta_f = u
        
        # 避免除零
        x_d_safe = x_d if abs(x_d) > 1e-4 else 1e-4

        # 计算 b1 到 b15
        b1 = (2 * CF + 2 * CR) / (M * x_d_safe)
        b2 = -phi_d - (2 * CF * (y_d + A_PARAM * phi_d) + 2 * CR * (y_d - B_PARAM * phi_d)) / (M * x_d_safe**2)
        b3 = phi_d - (2 * CF * delta_f) / (M * x_d_safe)
        b4 = -b2 # 论文似乎有误，b4应为phi_d + ...
        b5 = -x_d_safe - (2 * (A_PARAM*CF - B_PARAM*CR)) / (M * x_d_safe)
        b6 = (2 * (A_PARAM*CF - B_PARAM*CR)) / (M * x_d_safe) - x_d_safe
        
        b7 = (2 * A_PARAM * CF - 2 * B_PARAM * CR) / (IZ * x_d_safe)
        b8 = - (2 * A_PARAM * CF * (y_d + A_PARAM * phi_d) - 2 * B_PARAM * CR * (y_d - B_PARAM * phi_d)) / (IZ * x_d_safe**2)
        b9 = (2 * A_PARAM**2 * CF + 2 * B_PARAM**2 * CR) / (IZ * x_d_safe)
        
        b10 = -y_d * np.sin(phi) + x_d * np.cos(phi)
        b11 = np.sin(phi)
        b12 = -x_d * np.sin(phi) - y_d * np.cos(phi)
        
        b13 = y_d * np.cos(phi) + x_d * np.sin(phi)
        b14 = np.cos(phi)
        b15 = -x_d * np.cos(phi) + y_d * np.sin(phi)
        
        # 构建连续时间矩阵 F
        F = np.array([
            [b1, b2, 0, b5, 0, 0],
            [b4, 0, 0, b6, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [b7, b8, 0, b9, 0, 0],
            [b10, b11, b12, 0, 0, 0],
            [b13, b14, b15, 0, 0, 0]
        ])
        
        # 离散化
        return np.eye(STATE_SIZE) + F * DT

    def predict(self, u, imu_measurements):
        # 严格按照论文公式(12)进行预测
        x_ddot_imu, y_ddot_imu, phi_dot_imu = imu_measurements
        y_d, x_d, phi, phi_d, Y, X = self.x_est
        delta_f = u
        
        # 计算 Δξ_1,k
        delta_y_d = DT * y_ddot_imu
        delta_x_d = DT * x_ddot_imu
        delta_phi_d = DT * phi_dot_imu
        
        # Δphi_dot的计算 (公式有点奇怪, Ccf/Ccr的单位是N/rad, 和Iz/m单位不匹配，这里做简化)
        # 简化版：使用模型计算角加速度
        alpha_f = delta_f - (y_d + A_PARAM * phi_d) / x_d; alpha_r = -(y_d - B_PARAM * phi_d) / x_d
        Fyf = CF * alpha_f; Fyr = CR * alpha_r
        phi_ddot = (A_PARAM * Fyf - B_PARAM * Fyr) / IZ
        delta_phi_ddot = DT * phi_ddot

        delta_Y = DT * (x_d * np.sin(phi) + y_d * np.cos(phi))
        delta_X = DT * (x_d * np.cos(phi) - y_d * np.sin(phi))

        # 状态预测
        self.x_est += np.array([delta_y_d, delta_x_d, delta_phi_d, delta_phi_ddot, delta_Y, delta_X])
        
        # 协方差预测
        A1 = self.calculate_A1_matrix(self.x_est, u)
        self.P_est = A1 @ self.P_est @ A1.T + Q1

    def update_gps(self, z_gps):
        # 严格按照论文公式(15) (17) (18)
        H1 = np.zeros((2, STATE_SIZE))
        H1[0, 4] = 1 # Y
        H1[1, 5] = 1 # X

        S = H1 @ self.P_est @ H1.T + R1
        K1 = self.P_est @ H1.T @ np.linalg.inv(S)
        
        # 测量残差 (Error vector r_1,k)
        y_pred = np.array([self.x_est[4], self.x_est[5]])
        y = z_gps - y_pred
        
        # 更新
        self.x_est = self.x_est + K1 @ y
        self.P_est = (np.eye(STATE_SIZE) - K1 @ H1) @ self.P_est

# ... (generate_reference_path 函数不变) ...

# ==============================================================================
# 4. 严格对齐论文的 MPC (增量形式线性MPC)
# ==============================================================================
class MPCController:
    def __init__(self):
        # 这些矩阵在每次solve时都会重新计算
        self.A_aug, self.B_aug, self.C_aug = None, None, None
        self.solver = self._create_solver()

    def _create_solver(self):
        # 预先构建QP求解器框架，提高效率
        opti = ca.Opti()
        # 优化变量是控制增量序列
        self.dU = opti.variable(CONTROL_SIZE, NC)
        # 参数是当前状态和参考轨迹
        self.lambda_k = opti.parameter(STATE_SIZE + CONTROL_SIZE, 1)
        self.eta_ref = opti.parameter(2 * NP, 1) # [phi_ref_0, Y_ref_0, phi_ref_1, Y_ref_1, ...]
        
        # --- 构造QP问题 ---
        # 构造预测矩阵 (对应论文公式51的Kt, Mt)
        # 这部分代码在每次solve时运行，因为矩阵依赖于线性化点
        # 这里只搭框架
        
        cost = 0
        # 这里只是一个占位符，实际代价函数在solve中构造
        opti.minimize(cost)
        
        # 约束占位符
        
        opts = {'osqp': {'verbose': False}, 'print_time': False}
        opti.solver('osqp', opts) # 使用OSQP，一个高效的QP求解器
        return opti

    def _linearize_and_build_aug_matrices(self, state, u):
        # 在工作点 (state, u) 进行线性化，并构建增广矩阵
        # 对应论文公式 (48)
        A_d = np.zeros((STATE_SIZE, STATE_SIZE)) # 离散时间状态矩阵A
        B_d = np.zeros((STATE_SIZE, CONTROL_SIZE)) # 离散时间输入矩阵B
        
        # ... (在这里进行线性化，计算A_d, B_d) ...
        # (这部分和EKF的A1矩阵计算类似，但更简单)
        y_d, x_d, phi, phi_d, Y, X = state
        F_cont = np.zeros((STATE_SIZE, STATE_SIZE))
        G_cont = np.zeros((STATE_SIZE, CONTROL_SIZE))

        F_cont[0, 0] = -(CF + CR) / (M * x_d); F_cont[0, 3] = -(A_PARAM * CF - B_PARAM * CR) / (M * x_d) - x_d
        F_cont[2, 3] = 1.0
        F_cont[3, 0] = -(A_PARAM * CF - B_PARAM * CR) / (IZ * x_d)
        F_cont[3, 3] = -(A_PARAM**2 * CF + B_PARAM**2 * CR) / (IZ * x_d)
        F_cont[4, 0] = np.cos(phi); F_cont[4, 2] = -y_d * np.sin(phi) + x_d * np.cos(phi)
        F_cont[5, 0] = -np.sin(phi); F_cont[5, 2] = -y_d * np.cos(phi) - x_d * np.sin(phi)

        G_cont[0, 0] = -CF / M
        G_cont[3, 0] = -A_PARAM * CF / IZ

        A_d = np.eye(STATE_SIZE) + F_cont * DT
        B_d = G_cont * DT

        # 构建增广矩阵 A_aug, B_aug, C_aug (论文中叫 A_bar, B_bar, C_bar)
        self.A_aug = np.zeros((STATE_SIZE + CONTROL_SIZE, STATE_SIZE + CONTROL_SIZE))
        self.A_aug[0:STATE_SIZE, 0:STATE_SIZE] = A_d
        self.A_aug[0:STATE_SIZE, STATE_SIZE:] = B_d
        self.A_aug[STATE_SIZE:, STATE_SIZE:] = np.eye(CONTROL_SIZE)
        
        self.B_aug = np.zeros((STATE_SIZE + CONTROL_SIZE, CONTROL_SIZE))
        self.B_aug[0:STATE_SIZE, :] = B_d
        self.B_aug[STATE_SIZE:, :] = np.eye(CONTROL_SIZE)
        
        # C_aug 选择输出 phi 和 Y
        self.C_aug = np.zeros((2, STATE_SIZE + CONTROL_SIZE))
        self.C_aug[0, 2] = 1.0 # phi
        self.C_aug[1, 4] = 1.0 # Y
        
    def solve(self, state, u_last, ref_trajectory):
        # 1. 在当前点线性化并构建增广矩阵
        self._linearize_and_build_aug_matrices(state, u_last)
        
        # 2. 构建预测矩阵 (对应论文公式51的Kt, Mt)
        Kt = np.zeros((2 * NP, STATE_SIZE + CONTROL_SIZE))
        Mt = np.zeros((2 * NP, CONTROL_SIZE * NC))
        
        # 填充矩阵
        for i in range(NP):
            # A_aug_pow_i = np.linalg.matrix_power(self.A_aug, i + 1)
            # if i == 0:
            #     A_aug_pow_i_prev = np.eye(STATE_SIZE + CONTROL_SIZE)
            # else:
            #     A_aug_pow_i_prev = np.linalg.matrix_power(self.A_aug, i)

            if i == 0:
                A_aug_pow_i = self.A_aug
            else:
                A_aug_pow_i = A_aug_pow_i @ self.A_aug
            
            Kt[2*i:2*(i+1), :] = self.C_aug @ A_aug_pow_i
            
            for j in range(NC):
                if i >= j:
                    if i == j:
                        A_aug_pow_i_minus_j = np.eye(STATE_SIZE + CONTROL_SIZE)
                    else:
                        A_aug_pow_i_minus_j = np.linalg.matrix_power(self.A_aug, i - j)
                    Mt[2*i:2*(i+1), CONTROL_SIZE*j:CONTROL_SIZE*(j+1)] = self.C_aug @ A_aug_pow_i_minus_j @ self.B_aug

        # 3. 构造QP问题的 H 和 g 矩阵
        # min 0.5 * dU.T * H * dU + g.T * dU
        lambda_k = np.vstack([state.reshape(-1, 1), u_last.reshape(-1, 1)])
        eta_ref = ref_trajectory.T.flatten().reshape(-1, 1)
        
        Q_bar = scipy.linalg.block_diag(*([Q_MPC] * (NP - 1)), P_MPC)
        R_bar = scipy.linalg.block_diag(*([R_MPC] * NC))

        H = Mt.T @ Q_bar @ Mt + R_bar
        E = Kt @ lambda_k - eta_ref
        g = Mt.T @ Q_bar @ E

        # 4. 构造约束
        # 仅包含控制增量约束
        A_cons = np.eye(CONTROL_SIZE * NC)
        lb_cons = np.tile(DU_MIN, NC)
        ub_cons = np.tile(DU_MAX, NC)

        # TODO: 加入控制量约束 U_min <= u_k-1 + sum(du) <= U_max
        
        # 5. 求解QP
        import osqp
        solver = osqp.OSQP()
        solver.setup(P=scipy.sparse.csc_matrix(H), q=g, A=scipy.sparse.csc_matrix(A_cons), l=lb_cons, u=ub_cons, verbose=False)
        res = solver.solve()
        
        if res.info.status == 'solved':
            return res.x[0] # 返回第一个控制增量
        else:
            return 0.0 # 求解失败

# ... (主循环和可视化需要相应调整) ...

def main():
    print("开始基于的EKF和MPC仿真...")
    # ... 初始化 ...
    # ... 主循环 ...
    # (由于MPC接口大改，主循环需要重写)
    # ...
    # 鉴于重构复杂度，建议先专注于EKF部分的正确性，再切换到这个新的MPC。