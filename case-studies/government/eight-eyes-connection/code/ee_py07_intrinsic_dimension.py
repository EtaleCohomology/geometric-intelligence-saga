"""ee_py07 高い次元の地図と、低い固有次元のデータ（第12章の点検８、点検９）

35次元の空間の中に、本当は３次元の広がりしか持たないデータがあるとき、
TwoNN 法（Facco ら、2017年）で固有次元を推定する。
点検８（ワイルの法則）は、固有値の数の増え方から次元を見るが、35次元では必要な固有値の数が現実的でない。
"""
import numpy as np
from scipy.spatial import cKDTree

rng = np.random.default_rng(12)
def twonn(X):
    d, _ = cKDTree(X).query(X, k=3)
    mu = d[:, 2] / d[:, 1]
    return len(mu) / np.sum(np.log(mu))

n = 3000
Z = rng.uniform(0, 1, size=(n, 3))
A = rng.normal(size=(3, 35))
X = np.tanh(Z @ A) + 0.001 * rng.normal(size=(n, 35))
d_all = twonn(X)
print(f"35次元の空間の中のデータ：TwoNN の固有次元の推定 {d_all:.2f}（本当は３）")
assert 2.5 < d_all < 3.5

# 点検９：場所ごとの次元。一部で１つの向きがつぶれた（2次元に近い）場所を混ぜる
Z2 = Z.copy(); m = Z2[:, 0] < 0.3; Z2[m, 2] = 0.5
X2 = np.tanh(Z2 @ A) + 0.001 * rng.normal(size=(n, 35))
d_low, d_rest = twonn(X2[m]), twonn(X2[~m])
print(f"場所ごとの次元：つぶれた場所 {d_low:.2f}、そのほか {d_rest:.2f} → 黄信号")
assert d_low < d_rest - 0.5

# 点検８：ワイルの法則 N(λ) ∝ λ^(d/2)。λ を２倍にしたときの固有値の数の比
for d in (3, 35):
    print(f"{d:2d} 次元：λ を２倍にすると、固有値の数は {2**(d/2):,.0f} 倍")
assert 2 ** (35 / 2) > 1e5
