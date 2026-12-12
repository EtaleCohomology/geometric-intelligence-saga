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

# 推定で条件を課す：場所ごとに行きと帰りの時間から b を推定し、|b| ≤ 0.95 に抑える
rng = np.random.default_rng(10)
true_b = rng.uniform(0.0, 0.9, 30)
t_go = 1 / (1 + true_b) * (1 + rng.normal(0, 0.15, 30))
t_back = 1 / (1 - true_b) * (1 + rng.normal(0, 0.15, 30))
b_hat = (t_back - t_go) / (t_back + t_go)               # 素朴な推定（|b| < 1 を保証しない計算もありうる）
b_raw = b_hat * 1.25                                    # 条件を課さない回帰で、強さを大きめに出した場合の例
over = np.sum(np.abs(b_raw) >= 1)
b_con = np.clip(b_raw, -0.95, 0.95)
hit = np.where(np.abs(b_raw) >= 0.95)[0]
print(f"条件を課さない推定で |b| ≥ 1 の場所：{over} か所。条件を課すと、限界に引っかかった場所：{[int(i) for i in hit]}")
assert np.all(np.abs(b_con) < 1)

# 第14章：見積もり 1.5 倍（幅 1.3〜1.7 倍）と実際の比べ（架空の値）
actual = {"日本とドイツの在庫": 1.6, "ある通貨の相場": 1.4, "液化天然ガスの価格": 1.6, "海上保険の料率": 2.1}
for k, v in actual.items():
    print(f"{k}: 実際 {v} 倍 → {'入った' if 1.3 <= v <= 1.7 else '入らなかった'}")
assert sum(1.3 <= v <= 1.7 for v in actual.values()) == 3
