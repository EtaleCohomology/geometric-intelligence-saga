"""『二次元の影』エピローグ：ファン・デル・コルプト列、ハルトン列と、準モンテカルロ法。

- ２進法のファン・デル・コルプト列：1/2、1/4、3/4、1/8、5/8、…
- ハルトン列：横を２進法、縦を３進法で作る
- なめらかな関数の積分で、でたらめな点（モンテカルロ法）とハルトン列の誤差を比べる。
  でたらめな点の誤差は 1/√N、ハルトン列の誤差は、ほぼ 1/N の速さで小さくなる
"""
from fractions import Fraction as F
import math
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()


def vdc(n, base):
    """n を base 進法で書き、桁を左右に反転させて小数点の後ろに置く。"""
    r, d = F(0), F(1, base)
    while n:
        r += d * (n % base); n //= base; d /= base
    return r


assert [vdc(n, 2) for n in range(1, 6)] == [F(1, 2), F(1, 4), F(3, 4), F(1, 8), F(5, 8)]
assert [bin(n)[2:] for n in range(1, 6)] == ["1", "10", "11", "100", "101"]
print("２進法：", [str(vdc(n, 2)) for n in range(1, 6)])
print("ハルトン列（2, 3）：", [(str(vdc(n, 2)), str(vdc(n, 3))) for n in range(1, 5)])
assert [(vdc(n, 2), vdc(n, 3)) for n in range(1, 5)] == [(F(1, 2), F(1, 3)), (F(1, 4), F(2, 3)), (F(3, 4), F(1, 9)), (F(1, 8), F(4, 9))]

PRIMES = [2, 3, 5, 7, 11]
d = len(PRIMES)


def halton(N):
    return np.array([[float(vdc(n, b)) for b in PRIMES] for n in range(1, N + 1)])



def g(x):  # 各座標で (π/2)·sin(πx) は [0, 1] での積分が１なので、積の積分も１
    return np.prod((np.pi / 2) * np.sin(np.pi * x), axis=1)


Ns = [2 ** k for k in range(6, 15)]
H = halton(Ns[-1])
rng = np.random.default_rng(0)
err_q = [abs(g(H[:N]).mean() - 1) for N in Ns]
err_mc = [np.sqrt(np.mean([(g(rng.random((N, d))).mean() - 1) ** 2 for _ in range(30)])) for N in Ns]
for N, a, b in zip(Ns, err_mc, err_q):
    print(f"N = {N:5d}：でたらめな点の誤差 {a:.2e}、ハルトン列の誤差 {b:.2e}")
# 点を４倍にすると、でたらめな点の誤差は約半分
assert 0.35 < err_mc[-1] / err_mc[-3] < 0.7
assert err_q[-1] < err_mc[-1] / 10

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8))
R = rng.random((256, 2))
axes[0].scatter(R[:, 0], R[:, 1], s=6, color="#d1782a"); axes[0].set_title("でたらめな点（256 個）", fontsize=10)
axes[1].scatter(H[:256, 0], H[:256, 1], s=6, color="#2b7bb9"); axes[1].set_title("ハルトン列（底２と３、256 個）", fontsize=10)
for ax in axes[:2]:
    ax.set_aspect("equal"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
axes[2].loglog(Ns, err_mc, "o-", color="#d1782a", label="でたらめな点")
axes[2].loglog(Ns, err_q, "s-", color="#2b7bb9", label="ハルトン列")
axes[2].loglog(Ns, [err_mc[0] * math.sqrt(Ns[0] / N) for N in Ns], "--", color="#d1782a", lw=0.8, label="1/√N の線")
axes[2].loglog(Ns, [err_q[0] * Ns[0] / N for N in Ns], "--", color="#2b7bb9", lw=0.8, label="1/N の線")
axes[2].set_xlabel("点の数 N"); axes[2].set_ylabel("積分の誤差"); axes[2].legend(fontsize=8)
axes[2].set_title("５次元のなめらかな関数の積分", fontsize=10)
save(fig, "nj_py11_quasi_monte_carlo.jpg")
