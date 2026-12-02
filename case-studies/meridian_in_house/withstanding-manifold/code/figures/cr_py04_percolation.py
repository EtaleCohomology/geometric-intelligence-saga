"""『持ちこたえる多様体』第6章：パーコレーション。でたらめな取り除きと、線の多い点からの取り除き。

網の目：点 200 個の Barabási–Albert モデル（新しい点が２本の線を持つ。乱数の種 7）。
でたらめに取り除く：300 回の平均（乱数の種 0）。線の多い点から取り除く：はじめの線の数の多い順。
測る量：取り除いたあとに残った点のうち、いちばん大きな塊に入っている割合。
"""
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()


def lcc_frac(G, removed):
    """取り除いたあとに残った点のうち、いちばん大きな塊に入っている割合"""
    H = G.copy(); H.remove_nodes_from(removed)
    return max(len(c) for c in nx.connected_components(H)) / H.number_of_nodes()


n = 200
G = nx.barabasi_albert_graph(n, 2, seed=7)
deg = dict(G.degree)
order = [v for v, _ in sorted(G.degree, key=lambda t: -t[1])]
print(f"点 {n} 個、線 {G.number_of_edges()} 本。線の数の最大 {max(deg.values())}、中央値 {int(np.median(list(deg.values())))}")

k = int(0.2 * n)                                   # 20％ = 40 個
rng = np.random.default_rng(0)
rand = np.mean([lcc_frac(G, rng.choice(n, k, replace=False)) for _ in range(300)])
targ = lcc_frac(G, order[:k])
print(f"20％を取り除いたとき：でたらめ 約{rand:.1%}、線の多い点から 約{targ:.1%}")
assert 0.965 < rand < 0.98 and 0.10 < targ < 0.115   # 物語の「約97％」「約11％」

# 取り除く割合を 0〜40％ で変えた曲線
fr = np.arange(0, 0.41, 0.02)
rng = np.random.default_rng(0)
r_curve = [np.mean([lcc_frac(G, rng.choice(n, int(f * n), replace=False)) for _ in range(100)]) for f in fr]
t_curve = [lcc_frac(G, order[:int(f * n)]) for f in fr]

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(fr * 100, np.array(r_curve) * 100, "o-", color="#2b6cb0", ms=4, label="でたらめに取り除く（故障）")
ax.plot(fr * 100, np.array(t_curve) * 100, "s-", color="#c53030", ms=4, label="線の多い点から取り除く（狙われる）")
ax.axvline(20, color="#888", ls=":", lw=1)
ax.annotate(f"約{rand:.0%}", (20, rand * 100), (23, 88), fontsize=9, arrowprops=dict(arrowstyle="->", color="#2b6cb0"))
ax.annotate(f"約{targ:.0%}", (20, targ * 100), (24, 22), fontsize=9, arrowprops=dict(arrowstyle="->", color="#c53030"))
ax.set_xlabel("取り除いた点の割合（％）")
ax.set_ylabel("いちばん大きな塊に残る割合（％）")
ax.set_ylim(0, 105)
ax.set_title("点 200 個の仮の網の目（Barabási–Albert モデル）")
ax.legend(fontsize=8.5)
save(fig, "cr_py04_percolation.jpg")
