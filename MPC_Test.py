import numpy as np
import matplotlib.pyplot as plt
from MPC_Matrices import MPC_Matrices
from Prediction import Prediction

# 第一步：定义状态空间矩阵
A = np.array([[1, 0.1],
              [-1, 2]])
n = A.shape[0]

B = np.array([[0.2, 1],
              [0.5, 2]])
p = B.shape[1]

Q = np.array([[100, 0],
              [0,   1]])

F = np.array([[100, 0],
              [0,   1]])

R = np.array([[1,  0],
              [0, 0.1]])

k_steps = 100

X_K = np.zeros((n, k_steps + 1))
X_K[:, 0] = [20, -20]

U_K = np.zeros((p, k_steps))

N = 5  # 预测区间

# 计算 E, H 矩阵
E, H = MPC_Matrices(A, B, Q, R, F, N)

# 主循环
for k in range(k_steps):
    U_K[:, k] = Prediction(X_K[:, k], E, H, N, p)
    X_K[:, k + 1] = A @ X_K[:, k] + B @ U_K[:, k]

# 绘图
plt.figure(figsize=(10, 6))

plt.subplot(2, 1, 1)
for i in range(n):
    plt.plot(X_K[i, :], label=f'x{i+1}')
plt.legend()
plt.title('State Variables')
plt.grid(True)

plt.subplot(2, 1, 2)
for i in range(p):
    plt.plot(U_K[i, :], label=f'u{i+1}')
plt.legend()
plt.title('Control Inputs')
plt.grid(True)

plt.tight_layout()
plt.savefig('mpc_result.png', dpi=150)
print("图表已保存为 mpc_result.png")
