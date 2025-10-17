# mpc_controller.py
import casadi as ca
import numpy as np
from parameters import *

class MPCController:
    def __init__(self):
        self.opti = ca.Opti()
        self.setup_optimization_problem()

    def discrete_vehicle_model_casadi(self, state, u):
        """
        用于CasADi优化的离散化车辆模型符号表达式
        这是MPC的核心，必须与vehicle_model.py中的模型一致
        """
        # TODO: 在这里用CasADi的符号变量实现与 vehicle_model.py 中 update 函数相同的动力学
        # 这部分是复现的关键和难点
        y_dot, x_dot, phi, phi_dot, Y, X = state[0], VX, state[2], state[3], state[4], state[5]
        delta_f = u

        # 与 vehicle_model.py 中相同的微分方程
        y_ddot = (- (2*CF + 2*CR) / (M * x_dot) * y_dot -
                  ((2*A*CF - 2*B*CR) / (M * x_dot) + x_dot) * phi_dot +
                  (2*CF / M) * delta_f)
        
        phi_ddot = (- (2*A*CF - 2*B*CR) / (IZ * x_dot) * y_dot -
                    (2*A*A*CF + 2*B*B*CR) / (IZ * x_dot) * phi_dot +
                    (2*A*CF / IZ) * delta_f)

        X_dot = x_dot * ca.cos(phi) - y_dot * ca.sin(phi)
        Y_dot = x_dot * ca.sin(phi) + y_dot * ca.cos(phi)

        # 欧拉积分
        next_state = ca.vertcat(
            state[0] + y_ddot * DT,
            VX,
            state[2] + state[3] * DT,
            state[3] + phi_ddot * DT,
            state[4] + Y_dot * DT,
            state[5] + X_dot * DT
        )
        return next_state

    def setup_optimization_problem(self):
        """
        设置MPC优化问题
        """
        # --- 决策变量 ---
        self.X = self.opti.variable(STATE_SIZE, NP + 1) # 状态轨迹
        self.U = self.opti.variable(1, NP)             # 控制输入轨迹 (delta_f)

        # --- 参数 (在每个求解步骤中更新) ---
        self.X0 = self.opti.parameter(STATE_SIZE, 1)    # 初始状态
        self.X_ref = self.opti.parameter(STATE_SIZE, NP + 1) # 参考轨迹

        # --- 代价函数 ---
        cost = 0
        Q = np.diag(Q_MPC) # 只关心 Y 和 phi 的误差
        R = np.diag([R_MPC])
        
        for k in range(NP):
            # 跟踪误差代价
            state_error = self.X[4:6, k] - self.X_ref[4:6, k] # 仅考虑 X, Y 坐标误差
            phi_error = self.X[2, k] - self.X_ref[2, k]
            #cost += ca.mtimes([state_error.T, Q, state_error])
            cost += (self.X[4, k] - self.X_ref[4, k])**2 * Q_MPC[0] # Y error
            cost += (self.X[2, k] - self.X_ref[2, k])**2 * Q_MPC[1] # Phi error
            
            # 控制代价
            cost += ca.mtimes([self.U[:, k].T, R, self.U[:, k]])

        self.opti.minimize(cost)

        # --- 约束 ---
        for k in range(NP):
            # 动力学约束
            next_state_pred = self.discrete_vehicle_model_casadi(self.X[:, k], self.U[:, k])
            self.opti.subject_to(self.X[:, k+1] == next_state_pred)

        # 初始状态约束
        self.opti.subject_to(self.X[:, 0] == self.X0)

        # 控制量约束
        self.opti.subject_to(self.opti.bounded(-U_MAX, self.U, U_MAX))
        
        # TODO: 添加控制增量约束等其他论文中提到的约束

        # --- 设置求解器 ---
        opts = {'ipopt.print_level': 0, 'print_time': 0}
        self.opti.solver('ipopt', opts)

    def solve(self, current_state, reference_trajectory):
        """
        求解MPC问题
        :param current_state: 当前车辆状态 [y_dot, x_dot, phi, phi_dot, Y, X]
        :param reference_trajectory: 未来N步的参考轨迹 (STATE_SIZE, NP+1)
        :return: 优化的第一个控制输入 delta_f
        """
        # 设置参数
        self.opti.set_value(self.X0, current_state)
        self.opti.set_value(self.X_ref, reference_trajectory)

        try:
            sol = self.opti.solve()
            # 返回第一个控制动作
            return sol.value(self.U)[0, 0]
        except Exception as e:
            print(f"MPC solver failed: {e}")
            # 如果求解失败，返回一个安全值 (例如 0)
            return 0.0