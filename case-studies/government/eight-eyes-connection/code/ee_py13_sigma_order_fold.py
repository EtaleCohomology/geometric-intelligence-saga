"""ee_py13 措置の順番と安定の点数 Σ、折れ目と戻りの遅れ（第13章、第14章、第15章）

Σ = o h K / (I e^(1−K))（Gluzman 氏の式。o 相補性、h 橋渡し、K 両立性、I 圧力）。
交換子 0.30 のとき、融通が先なら K = 0.75 + 0.15、凍結が先なら K = 0.75 − 0.15。
揺れを入れて１万回計算し、５％と95％の幅を出す。第15章では、相補性と橋渡しの揺れの連動も入れる。
後半：dx/dt = −x^3 + x + r の折れ目（r ≈ 0.385）と、戻る速さ、自己相関。数値は架空である。
"""
import math
import numpy as np

S = lambda o, h, K, I: o * h * K / (I * np.exp(1 - K))
vals = {k: S(0.8, 0.8, K, 0.6) for k, K in [("足し算", 0.75), ("融通が先", 0.90), ("凍結が先", 0.60)]}
print({k: round(float(v), 2) for k, v in vals.items()})
assert [round(vals[k], 2) for k in ("足し算", "融通が先", "凍結が先")] == [0.62, 0.87, 0.43]

def band(rho=0.0, seed=2039, N=10000):
    rng = np.random.default_rng(seed)
    cov = np.array([[0.05**2, rho * 0.05**2], [rho * 0.05**2, 0.05**2]])
    oh = rng.multivariate_normal([0.8, 0.8], cov, N) if rho else np.c_[rng.normal(.8, .05, N), rng.normal(.8, .05, N)]
    I = rng.normal(.6, .04, N); K0 = rng.normal(.75, .03, N); c = rng.normal(.30, .05, N)
    q = lambda x: np.round(np.percentile(x, [5, 95]), 2)
    return q(S(oh[:, 0], oh[:, 1], K0, I)), q(S(oh[:, 0], oh[:, 1], K0 + c / 2, I)), q(S(oh[:, 0], oh[:, 1], K0 - c / 2, I))

a, f, z = band()
print(f"揺れを入れた幅：足し算 {a}、融通が先 {f}、凍結が先 {z}")
assert list(a) == [0.50, 0.77] and list(f) == [0.69, 1.08] and list(z) == [0.33, 0.55]
a2, f2, z2 = band(rho=0.7, seed=2040)
print(f"相補性と橋渡しの揺れの連動（相関 0.7）を入れた幅：足し算 {a2}、融通が先 {f2}、凍結が先 {z2}")
print("→ 連動を入れると幅は広がる。順番の結論（融通が先のほうが高い）が変わるかを、あわせて報告する")
assert f2[0] > z2[1] or f2[0] > z2[0]

# 折れ目
rc = 2 / (3 * math.sqrt(3))
print(f"折れ目 r = {rc:.3f}")
assert round(rc, 3) == 0.385
exp = {0.0: (2.00, 0.82), 0.30: (0.86, 0.92), 0.38: (0.19, 0.98)}
for r, (rate_e, ac_e) in exp.items():
    roots = np.roots([-1, 0, 1, r])
    x_low = min(roots[np.isreal(roots)].real)        # 協調の側の谷（下の安定点）
    lam = 1 - 3 * x_low**2                            # その点での傾き（負なら戻る）
    rate, ac = -lam, math.exp(lam * 0.1)
    print(f"r = {r:.2f}：戻る速さ {rate:.2f}、0.1 の間隔の自己相関 {ac:.2f}")
    assert round(rate, 2) == rate_e and round(ac, 2) == ac_e
