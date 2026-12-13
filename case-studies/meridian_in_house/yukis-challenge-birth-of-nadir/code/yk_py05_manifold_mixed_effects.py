"""
yk_py05  多様体の上の混合効果モデル（ロジスティックの多様体の場合）
本文：第5章「銀行休日」、第6章「４つの層」（第1階）

Schiratti, Allassonnière, Colliot, Durrleman（NeurIPS 2015, JMLR 2017）の考え方を
いちばん簡単な１次元の多様体で実装する。
  多様体 M = (0,1)、計量 g(p) = 1 / (p(1-p))^2
この計量では、測地線（速さが一定の道）はロジスティック曲線になる。
  集団の平均の軌道 γ0(t) = 1 / (1 + (1/p0 - 1) exp(-v0 (t - t0) / (p0 (1 - p0))))
  個体 i の軌道     γi(t) = γ0( αi (t - t0 - τi) + t0 )
αi は「進む速さ」、τi は「時刻のずれ」。
ここでは、値が 0 と 1 のあいだに入る量（たとえば、事業部の市場の占有率）を例にとる。

推定の方法の限り：論文の MCMC-SAEM ではなく、
  (1) 集団の母数を固定して、個体の (log αi, τi) を事前分布つきで最小二乗（MAP）
  (2) 個体の (log αi, τi) の平均が 0 になるように、集団の軌道 (p0, v0) を付け替える
を交互に繰り返す簡単な方法で推定する。
"""
import numpy as np
from scipy.optimize import minimize

t0 = 0.0
def gamma0(t, p0, v0):
    return 1.0 / (1.0 + (1.0 / p0 - 1.0) * np.exp(-v0 * (t - t0) / (p0 * (1 - p0))))
def gamma_i(t, p0, v0, la, tau):
    return gamma0(np.exp(la) * (t - t0 - tau) + t0, p0, v0)

# --- 測地線であることの確認：計量で測った速さ |γ'| / (γ(1-γ)) が一定 ---
p0, v0 = 0.3, 0.02
tt = np.linspace(-20, 20, 401); g = gamma0(tt, p0, v0)
dg = np.gradient(g, tt)
speed = np.abs(dg) / (g * (1 - g))
print(f"計量で測った速さ：最小 {speed[5:-5].min():.5f}, 最大 {speed[5:-5].max():.5f}（理論 {v0/(p0*(1-p0)):.5f}）")
assert np.ptp(speed[5:-5]) < 1e-3

# --- 模擬データ：同じ業種の 60 の事業部、40 四半期 ---
rng = np.random.default_rng(3)
P0, V0, SIG_LA, SIG_TAU, NOISE = 0.3, 0.02, 0.3, 6.0, 0.01
m, T = 60, 40
t = np.arange(T) - 20.0
LA = rng.normal(0, SIG_LA, m); TAU = rng.normal(0, SIG_TAU, m)
Y = np.array([gamma_i(t, P0, V0, la, ta) for la, ta in zip(LA, TAU)]) + rng.normal(0, NOISE, (m, T))
Y = np.clip(Y, 1e-3, 1 - 1e-3)

def fit_individual(y, tt, p0, v0, prior=True):
    def obj(z):
        r = y - gamma_i(tt, p0, v0, z[0], z[1])
        pen = (z[0] / SIG_LA) ** 2 + (z[1] / SIG_TAU) ** 2 if prior else 0.0
        return np.sum(r ** 2) / NOISE ** 2 + pen
    return minimize(obj, [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000}).x

def recenter(p0, v0, Z):
    """個体の (log α, τ) の平均が 0 になるように、集団の軌道を付け替える。
    計量で測った速さ c = v0 / (p0(1-p0)) を exp(平均 log α) 倍し、
    基準の点 p0 を、平均の時刻のずれだけ動かした点に置き換える。"""
    c = v0 / (p0 * (1 - p0)) * np.exp(Z[:, 0].mean())
    p_new = gamma0(t0 - Z[:, 1].mean(), p0, v0)
    return p_new, c * p_new * (1 - p_new)

p_hat, v_hat = 0.5, 0.01
for it in range(30):
    Z = np.array([fit_individual(y, t, p_hat, v_hat) for y in Y])
    p_new, v_new = recenter(p_hat, v_hat, Z)
    if abs(p_new - p_hat) < 1e-5 and abs(v_new - v_hat) < 1e-7:
        break
    p_hat, v_hat = p_new, v_new
print(f"集団の母数：p0 = {p_hat:.3f}（真 {P0}）, v0 = {v_hat:.4f}（真 {V0}）")
assert abs(p_hat - P0) < 0.05 and abs(v_hat - V0) < 0.005

# --- データの少ない事業部（6 四半期だけ）の先の 10 四半期を予測する ---
errs_pool, errs_alone = [], []
for rep in range(40):
    la, ta = rng.normal(0, SIG_LA), rng.normal(0, SIG_TAU)
    tt_obs, tt_fut = t[:6], t[6:16]
    y_obs = np.clip(gamma_i(tt_obs, P0, V0, la, ta) + rng.normal(0, NOISE, 6), 1e-3, 1 - 1e-3)
    y_fut = gamma_i(tt_fut, P0, V0, la, ta)
    z_pool = fit_individual(y_obs, tt_obs, p_hat, v_hat, prior=True)
    errs_pool.append(np.mean((gamma_i(tt_fut, p_hat, v_hat, *z_pool) - y_fut) ** 2))
    # 集団を使わず、この事業部だけで p0, v0, τ を当てはめる（時刻のずれと p0 は区別できないので τ=0）
    def obj(q):
        return np.sum((y_obs - gamma0(tt_obs, 1 / (1 + np.exp(-q[0])), q[1])) ** 2)
    q = minimize(obj, [0.0, 0.01], method="Nelder-Mead").x
    errs_alone.append(np.mean((gamma0(tt_fut, 1 / (1 + np.exp(-q[0])), q[1]) - y_fut) ** 2))
print(f"先の10四半期の平均二乗誤差：集団を使う {np.mean(errs_pool):.5f}, 自分だけ {np.mean(errs_alone):.5f}")
assert np.mean(errs_pool) < np.mean(errs_alone)
print("OK")
