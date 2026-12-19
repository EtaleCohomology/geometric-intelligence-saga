# ヒステリシス：dx/dt = r + x - x^3
# つまみ r を少しずつ上げ、そのあと少しずつ戻す。ボールがいる場所を記録する
import numpy as np

def settle(x, r, steps=4000, dt=0.01):
    """r を固定して、ボールが谷の底に落ち着くまで動かす（オイラー法）"""
    for _ in range(steps):
        x += dt * (r + x - x**3)
    return x

rs_up = np.round(np.arange(-1.0, 1.0001, 0.1), 2)
x = -1.3                     # 最初は下の谷にいる
up = {}
for r in rs_up:
    x = settle(x, r)
    up[r] = x
down = {}
for r in rs_up[::-1]:
    x = settle(x, r)
    down[r] = x

print("  r     上げていくとき   戻していくとき")
for r in [-0.5, -0.4, -0.3, 0.0, 0.3, 0.4, 0.5]:
    print(f"{r:+.1f}   {up[r]:+.3f}           {down[r]:+.3f}")

# 折り目の位置：r = x^3 - x の傾き 3x^2 - 1 が 0 になる x で、r = ∓2/(3√3)
r_fold = 2 / (3 * np.sqrt(3))
print(f"折れ目は r = -{r_fold:.4f} と r = +{r_fold:.4f}")

assert up[0.0] < 0 < down[0.0]          # 同じ r = 0 で、違う谷にいる
assert up[0.3] < 0 and up[0.4] > 0      # 上げていくと 0.3 と 0.4 の間で跳ぶ
assert down[-0.3] > 0 and down[-0.4] < 0
