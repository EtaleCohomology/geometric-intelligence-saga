"""yk_py11_leverage.py
ジュリアンのてこ比（leverage）を確認する。
上の多様体の６つの座標から、下の網の目の１本の線の強さを、１次式（６つの係数＋１つの定数）で決めるとする。
1. 新しい点 x0 での予測のばらつきは σ² × x0ᵀ(XᵀX)⁻¹x0（X は定数の列を含む表）になることを、模擬データで確認する
2. てこ比は、x0 が過去のデータの中心から離れるほど大きくなることを確認する
   （定数の列を含むとき、h(x0) = 1/n + (x0 − 平均)ᵀ (Xcᵀ Xc)⁻¹ (x0 − 平均)。Xc は座標から平均を引いた表）
"""
import numpy as np
rng = np.random.default_rng(11)
n, d, sigma = 6000, 6, 1.0
Z = rng.standard_normal((n, d))                 # 過去のデータの座標（上の多様体の６つの座標）
X = np.column_stack([np.ones(n), Z])            # 定数の列を足した表
XtX_inv = np.linalg.inv(X.T @ X)
beta = rng.standard_normal(d + 1)
def lev(z0):
    x0 = np.concatenate([[1.0], z0]); return x0 @ XtX_inv @ x0
mu = Z.mean(0); Zc = Z - mu; C_inv = np.linalg.inv(Zc.T @ Zc)
u = np.ones(d) / np.sqrt(d)                     # 中心から離れていく向き
rows = []
for r in (0, 1, 2, 4, 8):
    z0 = mu + r * u
    h = lev(z0); h2 = 1/n + (z0-mu) @ C_inv @ (z0-mu)
    assert abs(h - h2) < 1e-12
    rows.append((r, h))
    print(f"中心からの距離 {r}: てこ比 {h:.6f}  予測のばらつき σ²×h = {sigma**2*h:.6f}")
assert all(rows[i][1] < rows[i+1][1] for i in range(len(rows)-1))
# 予測のばらつきを、ノイズを入れ直して確認する
reps = 4000; z0 = mu + 4*u; x0 = np.concatenate([[1.0], z0]); preds = []
for _ in range(reps):
    y = X @ beta + sigma * rng.standard_normal(n)
    b = XtX_inv @ (X.T @ y); preds.append(x0 @ b)
emp = np.var(preds); th = sigma**2 * lev(z0)
print(f"距離4の点での予測のばらつき：模擬 {emp:.6f}  式 {th:.6f}")
assert abs(emp/th - 1) < 0.1
print("すべての確認に通った")
