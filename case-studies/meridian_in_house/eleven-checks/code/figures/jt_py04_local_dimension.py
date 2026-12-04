"""『十一の点検』第3章・第4章：場所ごとの次元（11の点検の９）。

線（１次元）と面（２次元）がつながった形から点を取り、各点の近くで次元を見積もる。
見積もりには Levina と Bickel（2004年）の最尤推定を使う。場所によって次元が違えば、
その形は、１つの多様体ではない。データは、説明のために作った架空のものである。
"""
import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
rng = np.random.default_rng(0)
line = np.c_[np.linspace(-3, 0, 600), np.zeros(600), np.zeros(600)]
plane = np.c_[rng.uniform(0, 3, 1800), rng.uniform(-1.5, 1.5, 1800), np.zeros(1800)]
X = np.vstack([line, plane]) + rng.normal(0, 0.003, (2400, 3))
label = np.r_[np.zeros(600), np.ones(1800)]

k = 20
tree = cKDTree(X)
d, _ = tree.query(X, k=k + 1)
d = d[:, 1:]
m_hat = 1.0 / np.mean(np.log(d[:, -1:] / d[:, :-1]), axis=1) * (k - 2) / (k - 1)   # Levina–Bickel

away = np.abs(X[:, 0]) > 0.6          # 線と面のつなぎ目から離れた点だけで比べる
m_line = np.median(m_hat[(label == 0) & away])
m_plane = np.median(m_hat[(label == 1) & away])
print(f"線の部分の次元の見積もり（中央値）: {m_line:.2f}")
print(f"面の部分の次元の見積もり（中央値）: {m_plane:.2f}")
assert 0.8 < m_line < 1.3 and 1.7 < m_plane < 2.3

fig, ax = plt.subplots(figsize=(7.2, 3.8))
sc = ax.scatter(X[:, 0], X[:, 1], c=np.clip(m_hat, 0.5, 3), cmap="viridis", s=6)
fig.colorbar(sc, ax=ax, label="その点の近くで見積もった次元")
ax.set_aspect("equal")
ax.set_title("場所ごとの次元：線の部分は約１、面の部分は約２")
save(fig, "jt_py04_local_dimension.jpg")
