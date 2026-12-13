"""
yk_py04  予測の調整（forecast reconciliation）
本文：第6章「足し算が合わない」「土曜日の朝」

会社全体 = 事業部A + 事業部B の階層。足し算の行列 S は
  [全体, A, B]^T = S [A, B]^T,  S = [[1,1],[1,0],[0,1]]
もとの予測 yhat を、足し算が合う予測 S b に直す。
  b = (S^T W^{-1} S)^{-1} S^T W^{-1} yhat
W は「どの予測をどれだけ信じないか」（予測の誤差の共分散）。
  W = I                → 同じ重さで信じる（OLS による調整）
  W = diag(4,1,1)      → 全体の誤差の分散を事業部の４倍と置く（WLS）
  W = 誤差の共分散の推定 → MinT（Wickramasuriya, Athanasopoulos, Hyndman, JASA 2019）
後半では、誤差の共分散がある模擬データで、MinT の調整のほうが OLS の調整より
誤差の分散の和（trace）が小さいことを、多数回の試行で確認する。
"""
import numpy as np

S = np.array([[1, 1], [1, 0], [0, 1]], dtype=float)

def reconcile(yhat, W):
    Wi = np.linalg.inv(W)
    G = np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)
    return S @ (G @ yhat)

yhat = np.array([100.0, 55.0, 50.0])
r_ols = reconcile(yhat, np.eye(3))
r_wls = reconcile(yhat, np.diag([4.0, 1, 1]))
print("同じ重さ          :", np.round(r_ols, 3))
print("全体の分散を４倍  :", np.round(r_wls, 3))
assert np.allclose(r_ols, [101.667, 53.333, 48.333], atol=1e-3)
assert np.allclose(r_wls, [103.333, 54.167, 49.167], atol=1e-3)
for r in (r_ols, r_wls):
    assert abs(r[0] - r[1] - r[2]) < 1e-9          # 足し算が合う（一貫性）
print(f"重さを変えただけで、全体の見通しが {r_wls[0]-r_ols[0]:.3f} 億円動く")

# --- 模擬データで MinT と OLS を比べる ---
rng = np.random.default_rng(7)
# 真の誤差の共分散：全体の予測は外れやすく、A と B の誤差は少し相関する
Sigma = np.array([[16.0, 2.0, 2.0],
                  [2.0, 4.0, 1.5],
                  [2.0, 1.5, 3.0]])
Lc = np.linalg.cholesky(Sigma)
def trial(n_train=40):
    # 過去 n_train 期の予測の誤差から共分散を推定（縮小推定：対角へ半分寄せる）
    E = (Lc @ rng.standard_normal((3, n_train))).T
    Wh = np.cov(E.T)
    Wh = 0.5 * Wh + 0.5 * np.diag(np.diag(Wh))
    b_true = np.array([55.0, 47.0]); y_true = S @ b_true
    yh = y_true + Lc @ rng.standard_normal(3)
    return reconcile(yh, np.eye(3)) - y_true, reconcile(yh, Wh) - y_true
errs = [trial() for _ in range(20000)]
e_ols = np.array([e[0] for e in errs]); e_mint = np.array([e[1] for e in errs])
tr_ols, tr_mint = e_ols.var(axis=0).sum(), e_mint.var(axis=0).sum()
print(f"誤差の分散の和：OLS の調整 {tr_ols:.2f}, MinT の調整 {tr_mint:.2f}")
assert tr_mint < tr_ols
print("OK")
