"""『十一の点検』第4章：固有値の増え方（ワイルの法則。11の点検の８）。

なめらかな d 次元の多様体では、λ 以下の固有値の数 N(λ) が、λ の d/2 乗に比例して増える。
対数で見た傾きは d/2。輪（１次元）と、平らなトーラスを区切った網の目（２次元）で確認する。
網の目では、固有値の小さいほう（ゆっくりした波）だけが、多様体の法則に従う。
"""
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()


def lap_eigs(G):
    return np.sort(nx.laplacian_spectrum(G))


ring = lap_eigs(nx.cycle_graph(400))
torus = lap_eigs(nx.grid_2d_graph(40, 40, periodic=True))


def slope(eigs, lo, hi):
    lams = np.geomspace(lo, hi, 25)
    N = np.array([np.sum(eigs <= l) for l in lams])
    return np.polyfit(np.log(lams), np.log(N), 1)[0], lams, N


s1, l1, N1 = slope(ring, 1e-3, 5e-2)
s2, l2, N2 = slope(torus, 5e-2, 0.6)
print(f"輪（１次元）の傾き: {s1:.3f}（理論は 1/2）")
print(f"平らなトーラスの網の目（２次元）の傾き: {s2:.3f}（理論は 2/2 = 1）")
assert abs(s1 - 0.5) < 0.08 and abs(s2 - 1.0) < 0.12

fig, ax = plt.subplots(figsize=(6.8, 4.4))
ax.loglog(l1, N1, "o-", color="#2b7bb9", label=f"輪（１次元）：傾き {s1:.2f}")
ax.loglog(l2, N2, "s-", color="#c0392b", label=f"平らなトーラス（２次元）：傾き {s2:.2f}")
ax.set_xlabel("固有値の大きさ λ（対数）")
ax.set_ylabel("λ 以下の固有値の数 N(λ)（対数）")
ax.set_title("ワイルの法則：傾きは、次元の半分")
ax.legend()
save(fig, "jt_py03_weyl_law.jpg")
