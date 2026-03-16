import numpy as np

def MPC_Matrices(A, B, Q, R, F, N):
    n = A.shape[0]  # A 是 n x n 矩阵
    p = B.shape[1]  # B 是 n x p 矩阵

    # 初始化 M 矩阵: (N+1)n x n
    M = np.zeros(((N + 1) * n, n))
    M[:n, :] = np.eye(n)

    # 初始化 C 矩阵: (N+1)n x N*p
    C = np.zeros(((N + 1) * n, N * p))

    tmp = np.eye(n)

    for i in range(1, N + 1):
        rows = slice(i * n, i * n + n)
        # 填充 C 矩阵
        C[rows, :] = np.hstack([tmp @ B, C[i * n - n:i * n, :N * p - p]])
        tmp = A @ tmp
        M[rows, :] = tmp

    # 定义 Q_bar 和 R_bar
    Q_bar = np.kron(np.eye(N), Q)
    Q_bar = np.block([
        [Q_bar, np.zeros((N * n, n))],
        [np.zeros((n, N * n)), F]
    ])
    R_bar = np.kron(np.eye(N), R)

    # 计算 G, E, H
    G = M.T @ Q_bar @ M        # n x n
    E = C.T @ Q_bar @ M        # NP x n
    H = C.T @ Q_bar @ C + R_bar  # NP x NP

    return E, H
