import numpy as np
from scipy.optimize import minimize

def Prediction(x_k, E, H, N, p):
    n_u = H.shape[0]  # N*p

    # 二次规划: min 0.5 * U^T H U + (E x_k)^T U
    def objective(U):
        return 0.5 * U @ H @ U + (E @ x_k) @ U

    def gradient(U):
        return H @ U + E @ x_k

    U0 = np.zeros(n_u)
    result = minimize(objective, U0, jac=gradient, method='BFGS')
    U_k = result.x

    # 取第一个控制输入
    u_k = U_k[:p]
    return u_k
