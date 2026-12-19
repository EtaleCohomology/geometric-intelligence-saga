# カスプの型：V(x) = x^4/4 + a x^2/2 + b x、dx/dt = -(x^3 + a x + b)
# (a, b) の平面で、谷がいくつあるかを数える
import numpy as np

def n_valleys(a, b):
    roots = np.roots([1, 0, a, b])                 # x^3 + a x + b = 0
    real = roots[np.abs(roots.imag) < 1e-9].real
    # 谷の条件：V''(x) = 3x^2 + a > 0
    return sum(1 for x in real if 3 * x**2 + a > 1e-12)

def inside_cusp(a, b):
    """境目の曲線 4a^3 + 27b^2 = 0 の内側なら True"""
    return 4 * a**3 + 27 * b**2 < 0

for a, b in [(-1, 0.0), (-1, 0.3), (-1, 0.5), (1, 0.0), (1, 0.5)]:
    print(f"a = {a:+d}, b = {b:+.1f}: 谷の数 {n_valleys(a, b)}  "
          f"カスプの内側 {inside_cusp(a, b)}")

# 格子の上で、谷が２つの点と、カスプの内側の点が一致するかを調べる
bad = 0
for a in np.linspace(-2, 2, 81):
    for b in np.linspace(-2, 2, 81):
        if abs(4 * a**3 + 27 * b**2) < 1e-6:
            continue                               # 境目の上は除く
        if (n_valleys(a, b) == 2) != inside_cusp(a, b):
            bad += 1
print("一致しなかった点の数:", bad)
assert bad == 0
print(f"a = -1 のときの幅：|b| < {2 / np.sqrt(27):.4f}")
