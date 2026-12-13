"""
yk_py09  「３日続けて超える」確率は、１日の確率の３乗か
本文：第6章「読み合わせ」

毎朝の食い違いが、しきい値を超える確率が１日あたり p = 5% のとき、
毎日の値がたがいに独立なら、３日続けて超える確率は p^3 = 0.0125% になる。
けれども、毎朝の食い違いは、前の日の値に似る（自己相関がある）。
ここでは、毎朝の値を自己回帰のモデル AR(1)
  z_t = φ z_{t-1} + sqrt(1 - φ^2) e_t,   e_t ~ N(0,1)
で表し（どの日も z_t ~ N(0,1) になる）、しきい値を１日の確率が 5% になる値に置いて、
「ある日から３日続けて超える」確率を、正規分布の式（数値積分）と、模擬データの両方で計算する。
"""
import numpy as np
from scipy import stats

p = 0.05
c = stats.norm.ppf(1 - p)

def prob_three_exact(phi):
    # (z1, z2, z3) は平均 0、共分散 [[1,φ,φ^2],[φ,1,φ],[φ^2,φ,1]] の多変量正規分布
    C = np.array([[1, phi, phi**2], [phi, 1, phi], [phi**2, phi, 1]])
    if phi == 0:
        return p**3
    # P(z1>c, z2>c, z3>c) = P(-z > -c) を、多変量正規の累積分布関数で計算する
    return stats.multivariate_normal(mean=np.zeros(3), cov=C).cdf(-c * np.ones(3))

def prob_three_sim(phi, T=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(T)
    z = np.empty(T); z[0] = e[0]
    s = np.sqrt(1 - phi**2)
    for t in range(1, T):
        z[t] = phi * z[t - 1] + s * e[t]
    x = z > c
    return np.mean(x[:-2] & x[1:-1] & x[2:])

print(f"１日の確率 p = {p:.0%}, 独立なら３日続けて超える確率 p^3 = {p**3:.4%}")
res = {}
for phi in [0.0, 0.5, 0.8, 0.95]:
    ex = prob_three_exact(phi)
    sim = prob_three_sim(phi) if phi in (0.0, 0.8) else None
    res[phi] = ex
    print(f"  自己相関 φ = {phi:<4}: 式で {ex:.4%}   模擬データで {("―" if sim is None else f"{sim:.4%}"):>8}   （p^3 の {ex / p**3:6.1f} 倍）")
assert abs(res[0.0] - p**3) < 1e-9
assert res[0.8] > 20 * p**3            # 自己相関があると、３乗よりずっと大きい
assert abs(prob_three_sim(0.8) - res[0.8]) / res[0.8] < 0.15
print("→ 毎日の値が独立でなければ、３乗は使えない。空振りの頻度は、過去の数で数える。")
print("OK")
