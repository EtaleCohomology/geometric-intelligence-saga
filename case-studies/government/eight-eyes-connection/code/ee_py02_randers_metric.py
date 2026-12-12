"""ee_py02 ランダース計量：行きと帰りで長さの違う定規（第3章、第10章、第13章、第14章）

ランダース計量 F(v) = sqrt(v^T A v) + b^T v は、向きによって長さが違う定規である。
定規として使えるのは、流れの強さ |b|（A で測った長さ）が１より小さいときに限る（第10章のパーカーの指摘）。
数値は架空のデータである。
"""
import numpy as np

A = np.eye(2)
def F(v, b):
    return float(np.sqrt(v @ A @ v) + b @ v)

# 第13章：b が 0.2 なら、帰りは行きの 1.2 ÷ 0.8 = 1.5 倍
b = np.array([0.2, 0.0])           # 流れの強さ 0.2。行き（−x の向き）は流れに乗り、帰り（+x の向き）は流れに逆らう
go, back = np.array([-1.0, 0.0]), np.array([1.0, 0.0])
ratio = F(back, b) / F(go, b)
print(f"行き {F(go, b):.2f}、帰り {F(back, b):.2f}、帰り÷行き = {ratio:.2f}")
assert abs(ratio - 1.5) < 1e-12

# 第10章：流れの強さが１を超えると、ある向きの長さが０以下になり、定規にならない
for s in (0.5, 0.99, 1.2):
    bb = np.array([s, 0.0])
    print(f"|b| = {s:4.2f}：いちばん短い向きの長さ {F(np.array([-1.0, 0.0]), bb):+.2f}")
assert F(np.array([-1.0, 0.0]), np.array([1.2, 0.0])) < 0

# 推定で条件を課す（第10章のパーカーの指摘）
# 場所ごとに、行きと帰りの所要時間を何回か測る。流れの向きに沿った距離を L、流れの強さを b とすると、
#   行き（流れに乗る） t = L (1 − b) + 揺れ、帰り（流れに逆らう） t = L (1 + b) + 揺れ
# 条件をつけない最小二乗法では、揺れのせいで |b| ≥ 1 の推定が出ることがある。
# 条件 |b| ≤ 0.95 をつけた最小二乗法（L-BFGS-B の範囲の制約）で推定し直し、限界に引っかかった場所を表にする。
from scipy.optimize import minimize
rng = np.random.default_rng(10)
n_loc, n_trip = 12, 4
true_L = rng.uniform(1.0, 2.0, n_loc)
true_b = np.r_[rng.uniform(0.1, 0.6, n_loc - 3), [0.93, 0.96, 0.98]]     # 最後の３か所は流れが強い
t_go = true_L[:, None] * (1 - true_b[:, None]) + rng.normal(0, 0.08, (n_loc, n_trip))
t_back = true_L[:, None] * (1 + true_b[:, None]) + rng.normal(0, 0.08, (n_loc, n_trip))

def sse(params, g, k):
    L, bb = params
    return np.sum((g - L * (1 - bb))**2) + np.sum((k - L * (1 + bb))**2)

rows = []
for k in range(n_loc):
    g, bk = t_go[k], t_back[k]
    a_hat, c_hat = (g.mean() + bk.mean()) / 2, (bk.mean() - g.mean()) / 2    # 条件なし（L と L·b の最小二乗）
    b_free = c_hat / a_hat
    res = minimize(sse, x0=[a_hat, np.clip(b_free, -0.9, 0.9)], args=(g, bk),
                   method="L-BFGS-B", bounds=[(1e-6, None), (-0.95, 0.95)])
    L_c, b_c = res.x
    rows.append((k, true_b[k], b_free, b_c, abs(b_c) >= 0.95 - 1e-6))
print("場所  本当の b  条件なしの推定  条件つきの推定  限界")
for k, tb, bf, bc, hit in rows:
    print(f"{k:3d}   {tb:6.2f}   {bf:10.3f}    {bc:10.3f}    {'引っかかった' if hit else ''}")
assert all(abs(bc) <= 0.95 + 1e-9 for _, _, _, bc, _ in rows)
hits = [k for k, *_, h in rows if h]
print("限界に引っかかった場所：", hits)
assert len(hits) >= 1 and all(k >= n_loc - 3 for k in hits)

# 第14章：見積もり 1.5 倍（幅 1.3〜1.7 倍）と実際の比べ（架空の値）
actual = {"日本とドイツの在庫": 1.6, "ある通貨の相場": 1.4, "液化天然ガスの価格": 1.6, "海上保険の料率": 2.1}
for k, v in actual.items():
    print(f"{k}: 実際 {v} 倍 → {'入った' if 1.3 <= v <= 1.7 else '入らなかった'}")
assert sum(1.3 <= v <= 1.7 for v in actual.values()) == 3
