"""
yk_py01  階層ベイズモデルの引き寄せ（学校の平均点の例）
本文：第1章「学校の平均点」

正規分布の階層モデル
  生徒 j の点     y_ij ~ N(theta_i, sigma^2)
  クラスの実力   theta_i ~ N(mu, tau^2)
のもとで、クラス i の実力の事後平均は
  E[theta_i | データ] = (n_i * ybar_i + k * mu) / (n_i + k),  k = sigma^2 / tau^2
になる。k は「学校全体の平均を何人分の生徒として混ぜるか」を表す。
本文の「10人分」は k = 10 にあたる。

後半では、k を決め打ちせず、多数のクラスのデータから
tau^2 をモーメント法で推定する（経験ベイズ）。
"""
import numpy as np

def shrink(ybar, n, mu, k):
    return (n * ybar + k * mu) / (n + k)

# --- 本文の数 ---
mu, k = 60.0, 10.0
a = shrink(80.0, 3, mu, k)
b = shrink(70.0, 30, mu, k)
print(f"A組（3人, 80点）→ {a:.3f} 点")
print(f"B組（30人, 70点）→ {b:.3f} 点")
assert abs(a - 64.615) < 1e-3 and abs(b - 67.5) < 1e-9

# 引き寄せの割合（学校の平均の重み）は k/(n+k)
print(f"A組の学校の平均の重み = {k/(3+k):.3f}, B組 = {k/(30+k):.3f}")

# --- 経験ベイズ：k をデータから推定する ---
rng = np.random.default_rng(1)
sigma, tau, mu_true = 15.0, 5.0, 60.0          # 真の k = 225/25 = 9
m = 200                                         # クラスの数
n = rng.integers(3, 40, size=m)                 # クラスごとの人数
theta = rng.normal(mu_true, tau, size=m)
ybar = np.array([rng.normal(t, sigma, size=ni).mean() for t, ni in zip(theta, n)])

mu_hat = np.average(ybar, weights=n)
# Var(ybar_i) = tau^2 + sigma^2/n_i を使うモーメント法
tau2_hat = max(np.mean((ybar - mu_hat) ** 2 - sigma**2 / n), 1e-9)
k_hat = sigma**2 / tau2_hat
post = shrink(ybar, n, mu_hat, k_hat)
mse_raw = np.mean((ybar - theta) ** 2)
mse_post = np.mean((post - theta) ** 2)
print(f"推定した k = {k_hat:.2f}（真の値 9）")
print(f"実力との平均二乗誤差：引き寄せなし {mse_raw:.2f}, 引き寄せあり {mse_post:.2f}")
assert mse_post < mse_raw
# クラスが少ないと k の推定がぶれる（倉田教授の「交換可能性とデータの量」の指摘）
ks = []
for rep in range(500):
    idx = rng.choice(m, size=4, replace=False)
    yb, nn = ybar[idx], n[idx]
    mh = np.average(yb, weights=nn)
    t2 = np.mean((yb - mh) ** 2 - sigma**2 / nn)
    ks.append(np.inf if t2 <= 0 else sigma**2 / t2)
ks = np.array(ks)
print(f"クラスが４つだけのとき：k を推定できない（tau^2 ≤ 0）割合 {np.mean(~np.isfinite(ks)):.2f}, "
      f"推定できた k の中央値 {np.median(ks[np.isfinite(ks)]):.1f}, 四分位の幅 "
      f"{np.percentile(ks[np.isfinite(ks)],25):.1f}〜{np.percentile(ks[np.isfinite(ks)],75):.1f}")
print("OK")
