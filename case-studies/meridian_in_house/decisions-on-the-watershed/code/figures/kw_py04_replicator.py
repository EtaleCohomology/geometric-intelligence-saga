# レプリケーター方程式（２つの選び方）：仕返しをする国の割合 x
# dx/dt = x (1 - x) (f_する - f_しない)
# 得点の表（数は説明のための架空のもの）
#   自分が「する」：相手も「する」なら 3、相手が「しない」なら 0
#   自分が「しない」：相手が「する」なら 1、相手も「しない」なら 2
import numpy as np

A = np.array([[3.0, 0.0],
              [1.0, 2.0]])

def payoffs(x):
    p = np.array([x, 1 - x])
    return A @ p                   # [f_する, f_しない]

def step(x, dt=0.01):
    f = payoffs(x)
    return x + dt * x * (1 - x) * (f[0] - f[1])

# 分かれ目：f_する = f_しない となる x
x_star = (A[1, 1] - A[0, 1]) / (A[0, 0] - A[1, 0] - A[0, 1] + A[1, 1])
print(f"分かれ目の割合 x* = {x_star:.3f}")

for x0 in [0.30, 0.45, 0.55, 0.70]:
    x = x0
    for _ in range(5000):
        x = step(x)
    print(f"始めの割合 {x0:.2f} → 行き着く割合 {x:.3f}")

assert abs(x_star - 0.5) < 1e-12
