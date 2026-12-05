"""『二次元の影』第4章：３つの楕円曲線の j 不変量、なめらかさ、３の時計の上の点、複素数の世界の形。

y² = x³ − x + 1、y² = x³ − x、y² = x³ + x + 1。
- j 不変量 1728·4a³/(4a³ + 27b²)：−6912/23、1728、6912/31（３つとも違う）
- ３の時計の上の点（無限に遠い点を除く）：６個、３個、３個。２の時計では、どれもなめらかでない
- 複素数の世界では、平行四辺形の形を決める数 τ（タウ）が、j 不変量から決まる
"""
from fractions import Fraction as F
import mpmath as mp
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
curves = [("y² = x³ − x + 1", -1, 1), ("y² = x³ − x", -1, 0), ("y² = x³ + x + 1", 1, 1)]


def j_inv(a, b):
    return F(1728 * 4 * a ** 3, 4 * a ** 3 + 27 * b ** 2)


def affine_points(p, a, b):
    return [(x, y) for x in range(p) for y in range(p) if (y * y - x ** 3 - a * x - b) % p == 0]


def singular_points(p, a, b):
    """曲線の上で、2y と 3x² + a が同時に０になる点（素数の時計の目盛りの中で探す）。"""
    return [(x, y) for (x, y) in affine_points(p, a, b) if (2 * y) % p == 0 and (3 * x * x + a) % p == 0]


expect_j = [F(-6912, 23), F(1728), F(6912, 31)]
expect_F3 = [6, 3, 3]
for (name, a, b), ej, n3 in zip(curves, expect_j, expect_F3):
    assert 4 * a ** 3 + 27 * b ** 2 != 0
    assert j_inv(a, b) == ej
    assert len(affine_points(3, a, b)) == n3 and not singular_points(3, a, b)
    assert singular_points(2, a, b)
    print(f"{name}：j = {j_inv(a, b)}、３の時計の点 {affine_points(3, a, b)}、２の時計のなめらかでない点 {singular_points(2, a, b)}")
# なめらかでない例
assert 4 * (-3) ** 3 + 27 * 2 ** 2 == 0 and 4 * 0 + 27 * 0 == 0
# x³ + y³ = 1 は y² = x³ − 432 に直せる。どちらも j = 0
assert j_inv(0, -432) == 0
print("y² = x³ − 3x + 2 と y² = x³ は 4a³ + 27b² = 0（楕円曲線ではない）。y² = x³ − 432 の j は 0")

# τ を、j(τ) = 1728·J(τ)（mpmath の kleinj が J）から数値で求める
mp.mp.dps = 30
taus = []
for (name, a, b), guess in zip(curves, [0.5 + 1.07j, 1j, 0.34 + 0.94j]):
    target = mp.mpf(j_inv(a, b).numerator) / j_inv(a, b).denominator / 1728
    tau = mp.findroot(lambda t: mp.kleinj(t) - target, mp.mpc(guess))
    taus.append(complex(tau))
    print(f"{name}：τ ≈ {complex(tau):.4f}")
assert abs(taus[1] - 1j) < 1e-8

fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6))
for ax, (name, a, b), tau in zip(axes, curves, taus):
    vs = [0, 1, 1 + tau, tau, 0]
    ax.plot([v.real if isinstance(v, complex) else v for v in vs],
            [v.imag if isinstance(v, complex) else 0 for v in vs], color="#2b7bb9", lw=2)
    ax.set_aspect("equal"); ax.set_xlim(-0.2, 1.6); ax.set_ylim(-0.2, 1.3)
    ax.set_title(f"{name}\nj = {j_inv(a, b)}、τ ≈ {tau.real:.3f} + {tau.imag:.3f}i", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("向かい合う辺を貼り合わせる平行四辺形（複素数の世界の楕円曲線）", fontsize=11)
save(fig, "nj_py05_three_curves.jpg")
