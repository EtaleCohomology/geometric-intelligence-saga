"""
yk_py06  「学校を大きくする」：同じ業種のほかの会社の事業部で引き寄せ、過去の数で検証する
本文：第5章「銀行休日」、第6章「２つの答え」（倉田教授の３行の返事）

事業部 j の四半期の成長率  g_jt ~ N(θ_j, σ^2)
事業部の平均の成長率      θ_j ~ N(μ_G, τ_G^2)   （G は、国と規模で分けたグループ）
依頼主の４つの事業部の θ を、短い履歴から推定して、次の四半期の成長率を予測する。

比べる４つの予測
  (a) 自分だけ        ：その事業部の過去の平均
  (b) 自分の会社      ：依頼主の４つの事業部だけで引き寄せ（学校が小さい）
  (c) 国と規模で分けた同業：依頼主と同じグループの事業部で引き寄せ
  (d) 分けない同業    ：違うグループもまぜた事業部で引き寄せ
倉田教授の返事のとおり、「引き寄せた予測が引き寄せない予測より当たっていたか」を
過去の数で（後ろ向きに）確認する。数はすべて模擬データである。
"""
import numpy as np
rng = np.random.default_rng(11)
SIG = 4.0                                   # 四半期の成長率のばらつき（%）
GROUPS = {"同じ国・同じ規模": (2.0, 1.0), "違う国・違う規模": (6.0, 1.0)}  # (μ_G, τ_G)

def eb_shrink(hist_means, n_obs, pool_means):
    """pool_means（グループの事業部の平均の成長率の推定）から μ, τ^2 をモーメント法で推定し、
    hist_means を引き寄せる。"""
    mu = pool_means.mean()
    tau2 = max(pool_means.var(ddof=1) - SIG**2 / n_obs, 1e-6)
    k = SIG**2 / tau2
    return (n_obs * hist_means + k * mu) / (n_obs + k)

def one_client(n_hist=8, n_peers=80):
    mu_c, tau_c = GROUPS["同じ国・同じ規模"]
    mu_o, tau_o = GROUPS["違う国・違う規模"]
    th_client = rng.normal(mu_c, tau_c, 4)
    th_same = rng.normal(mu_c, tau_c, n_peers)
    th_other = rng.normal(mu_o, tau_o, n_peers)
    H = lambda th: rng.normal(th[:, None], SIG, (len(th), n_hist)).mean(axis=1)
    h_client, h_same, h_other = H(th_client), H(th_same), H(th_other)
    nxt = rng.normal(th_client, SIG)        # 次の四半期の実際の成長率
    f = {
        "(a) 自分だけ": h_client,
        "(b) 自分の会社": eb_shrink(h_client, n_hist, h_client),
        "(c) 国と規模で分けた同業": eb_shrink(h_client, n_hist, h_same),
        "(d) 分けない同業": eb_shrink(h_client, n_hist, np.concatenate([h_same, h_other])),
    }
    return {k: np.mean((v - nxt) ** 2) for k, v in f.items()}, {k: np.mean((v - th_client) ** 2) for k, v in f.items()}

res = [one_client() for _ in range(5000)]
print("次の四半期の予測の平均二乗誤差（後ろ向きの検証。5000 社の模擬データの平均）")
mse = {}
for k in res[0][0]:
    mse[k] = np.mean([r[0][k] for r in res]); th = np.mean([r[1][k] for r in res])
    print(f"  {k:<16}: 予測の誤差 {mse[k]:.3f}  （平均の成長率の推定の誤差 {th:.3f}）")
assert mse["(c) 国と規模で分けた同業"] < mse["(a) 自分だけ"]
assert mse["(c) 国と規模で分けた同業"] < mse["(d) 分けない同業"]
assert mse["(d) 分けない同業"] > mse["(c) 国と規模で分けた同業"]
print("→ 分けた同業で引き寄せると当たる。違うグループをまぜると当たらなくなる。")
print("OK")
