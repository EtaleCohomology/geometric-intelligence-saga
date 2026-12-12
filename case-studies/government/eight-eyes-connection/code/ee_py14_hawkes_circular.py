"""ee_py14 ホークス過程と、円周の上の統計（第10章）

投稿の時刻の列を、外から来る出来事（本震）と、それが引き起こす出来事（余震）に分ける。
強さ λ(t) = μ + s(t) Σ_{t_i<t} α β e^(−β (t − t_i))。
μ は外から来る率、α は１つの出来事が平均して引き起こす出来事の数（引き継ぐ強さ）、β は減り方。
s(t) は１日の生活のリズム（平均１、ヨーロッパの昼すぎの14時に山）で、余震を起こす人々が反応しやすい時間帯を表す。
1. オガタの間引き法で、この過程の時刻の列を作る
2. 最尤法で μ、α、β を推定し、α < 1 を確認する
3. 各出来事が本震である確率 μ / λ(t_j) で、本震と余震に分ける（確率的な仕分け）
4. 本震と余震の時刻を、１日を一周とする文字盤の上の矢印にして平均し、矢印の長さ R とレイリー検定で調べる
数値はすべて架空のデータで、乱数の種を固定している。
"""
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(1019)
T = 60.0                                   # 日
MU, ALPHA, BETA = 2.0, 0.6, 6.0            # 本当の値（１日あたりの率、引き継ぐ強さ、減り方）
assert ALPHA < 1
s = lambda t: 1 + 0.9 * np.cos(2 * np.pi * ((t % 1.0) * 24 - 14) / 24)
S_MAX = 1.9

# 1. オガタの間引き法
def simulate():
    ts, t, exc = [], 0.0, 0.0             # exc = Σ α β e^(−β (t − t_i))（時間とともに減る）
    while True:
        lam_bar = MU + S_MAX * exc         # 次の出来事までの強さの上限
        w = rng.exponential(1 / lam_bar)
        exc *= np.exp(-BETA * w); t += w
        if t > T:
            return np.array(ts)
        if rng.uniform() * lam_bar <= MU + s(t) * exc:
            ts.append(t); exc += ALPHA * BETA

ts = simulate()
print(f"作った出来事：{len(ts)} 件（{T:.0f} 日）")

# 2. 最尤法。対数尤度 = Σ log λ(t_j) − ∫_0^T λ(t) dt
def compensator_kernel(beta):
    # 各出来事 t_i について ∫_{t_i}^{T} s(t) β e^(−β (t − t_i)) dt を数値積分で求める（減り方が速いので２日先までで十分）
    out = np.empty(len(ts))
    u = np.linspace(0, min(2.0, T), 4001)
    for k, ti in enumerate(ts):
        uu = u[u <= T - ti]
        f = s(ti + uu) * beta * np.exp(-beta * uu)
        out[k] = np.trapezoid(f, uu) if len(uu) > 1 else 0.0
    return out

def negloglik(p):
    mu, alpha, beta = np.exp(p)
    lam = np.empty(len(ts)); exc = 0.0; prev = 0.0
    for j, tj in enumerate(ts):
        exc *= np.exp(-beta * (tj - prev)); prev = tj
        lam[j] = mu + s(tj) * exc
        exc += alpha * beta
    return -(np.sum(np.log(lam)) - mu * T - alpha * compensator_kernel(beta).sum())

res = minimize(negloglik, x0=np.log([1.0, 0.3, 3.0]), method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6})
mu_h, alpha_h, beta_h = np.exp(res.x)
print(f"最尤推定：μ = {mu_h:.2f}（本当 {MU}）、α = {alpha_h:.2f}（本当 {ALPHA}）、β = {beta_h:.2f}（本当 {BETA}）")
assert alpha_h < 1
assert abs(mu_h - MU) < 0.6 and abs(alpha_h - ALPHA) < 0.2

# 3. 確率的な仕分け：出来事 j が本震である確率は μ / λ(t_j)
exc, prev, p_bg = 0.0, 0.0, []
for tj in ts:
    exc *= np.exp(-beta_h * (tj - prev)); prev = tj
    lam = mu_h + s(tj) * exc
    p_bg.append(mu_h / lam); exc += alpha_h * beta_h
p_bg = np.array(p_bg)
main, after = ts[p_bg >= 0.5], ts[p_bg < 0.5]
print(f"本震らしい出来事 {len(main)} 件、余震らしい出来事 {len(after)} 件（余震の割合の目安 α = {alpha_h:.2f}）")

# 4. 円周の上の統計
def resultant(times):
    z = np.mean(np.exp(2j * np.pi * (times % 1.0)))
    return abs(z), (np.angle(z) % (2 * np.pi)) / (2 * np.pi) * 24

def rayleigh_p(times):
    n = len(times); R, _ = resultant(times); Z = n * R**2
    return np.exp(-Z) * (1 + (2 * Z - Z**2) / (4 * n) - (24 * Z - 132 * Z**2 + 76 * Z**3 - 9 * Z**4) / (288 * n**2))

Rm, hm = resultant(main); Ra, ha = resultant(after)
print(f"本震：矢印の長さ R = {Rm:.2f}（レイリー検定 p = {rayleigh_p(main):.2f}）")
print(f"余震：矢印の長さ R = {Ra:.2f}、向き {ha:.1f} 時ごろ（レイリー検定 p = {rayleigh_p(after):.1e}）")
assert Rm < 0.2 and Ra > 0.3 and 12 <= ha <= 16
print("→ 本震には１日の決まった時刻がない。ただし、交代で出しているのか、機械が時刻を散らしているのかは、このデータでは見分けられない")
