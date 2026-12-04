"""『十一の点検』第4章：網の目の広がり方（11の点検の11）。

碁盤の目では、r 歩以内で届く点の数は 2r² + 2r + 1 個（歩数の２乗で増える。２次元）。
最初に３本、その先は２本ずつに分かれる木では、r 歩以内で 3 × 2^r − 2 個（一歩ごとにほぼ２倍）。
どんな d を選んでも、d 乗の増え方では追いつかない。
"""
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
R = 10


def reach_counts(G, src, R):
    dist = nx.single_source_shortest_path_length(G, src, cutoff=R)
    d = np.array(list(dist.values()))
    return [int(np.sum(d <= r)) for r in range(1, R + 1)]


grid = nx.grid_2d_graph(2 * R + 1, 2 * R + 1)
g = reach_counts(grid, (R, R), R)
tree = nx.Graph()
tree.add_node(0)
frontier, nxt = [0], 1
for depth in range(R):
    new = []
    for u in frontier:
        for _ in range(3 if depth == 0 else 2):
            tree.add_edge(u, nxt); new.append(nxt); nxt += 1
    frontier = new
t = reach_counts(tree, 0, R)
for r in range(1, R + 1):
    assert g[r - 1] == 2 * r * r + 2 * r + 1
    assert t[r - 1] == 3 * 2 ** r - 2
print("r 歩以内で届く点の数（r = 1〜10）")
print("碁盤の目:", g)
print("枝分かれする木:", t)
print("r = 10：碁盤の目", g[-1], "個、木", t[-1], "個")

# 傾き（対数で見た増え方）：碁盤の目は２に近づき、木は r とともに大きくなり続ける
rs = np.arange(1, R + 1)
slope_g = np.diff(np.log(g)) / np.diff(np.log(rs))
slope_t = np.diff(np.log(t)) / np.diff(np.log(rs))
print("碁盤の目の局所的な傾き:", np.round(slope_g, 2))
print("木の局所的な傾き:", np.round(slope_t, 2))

fig, ax = plt.subplots(figsize=(6.8, 4.4))
ax.loglog(rs, g, "o-", label="碁盤の目（2r² + 2r + 1）", color="#2b7bb9")
ax.loglog(rs, t, "s-", label="枝分かれする木（3 × 2^r − 2）", color="#c0392b")
ax.loglog(rs, 2 * rs ** 2, "--", color="#999", label="2r²（２乗の増え方）")
ax.set_xlabel("歩数 r（対数）")
ax.set_ylabel("r 歩以内で届く点の数（対数）")
ax.set_title("網の目の広がり方：２乗で増えるか、倍々で増えるか")
ax.legend()
save(fig, "jt_py02_reach_growth.jpg")
