# 这是应该在 vehicle_model.py 文件中的内容
import numpy as np
from parameters import * # 确保 parameters.py 文件也存在且有内容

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
        self.state[2] += phi_dot * DT
        self.state[3] += phi_ddot * DT
        self.state[4] += Y_dot * DT
        self.state[5] += X_dot * DT

    def get_state(self):
        return self.state