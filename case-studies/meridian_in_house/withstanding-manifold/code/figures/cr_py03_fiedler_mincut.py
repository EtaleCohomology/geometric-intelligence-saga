"""『持ちこたえる多様体』第5章〜第7章：フィードラー値と最小カット。

４つの点がすべて結ばれた塊を２つ作り、塊のあいだを１本、または２本の線で結ぶ。
ラプラシアン行列 L = D − A の２番目に小さい固有値（フィードラー値）と、
最小カット（２つに分けるのに切る線の最少本数）を比べる。図は架空のものである。
"""
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()


def two_blocks(bridges):
    G = nx.complete_graph(4)                                   # 0〜3：ロンドン本社のシステム
    G.add_edges_from((a + 4, b + 4) for a, b in nx.complete_graph(4).edges())   # 4〜7：社外のデータセンター
    G.add_edges_from(bridges)
    return G


cases = {"線が１本": two_blocks([(0, 4)]), "線が２本": two_blocks([(0, 4), (1, 5)])}
res = {}
for name, G in cases.items():
    L = nx.laplacian_matrix(G, nodelist=range(8)).toarray().astype(float)
    D = np.diag(np.diag(L)); A = D - L
    assert np.allclose(L, D - A)
    w, v = np.linalg.eigh(L)
    cut = nx.minimum_edge_cut(G)
    side = (v[:, 1] > 0).astype(int)                           # フィードラーベクトルの符号で２つに分ける
    res[name] = (w, v[:, 1], cut)
    B = nx.incidence_matrix(G, nodelist=range(8), oriented=True).toarray()   # 行が点、列が線
    assert np.allclose(B @ B.T, L)                             # ０次のホッジ・ラプラシアン B Bᵀ は L と同じ表
    print(f"{name}：B Bᵀ = L を確認。固有値（小さい順）{np.round(w, 3)}")
    print(f"        フィードラー値 {w[1]:.3f}、最小カットの本数 {len(cut)} {sorted(cut)}、符号で分けた組 {side}")
    assert abs(w[0]) < 1e-9
    assert w[1] <= nx.node_connectivity(G) + 1e-12            # フィードラーの不等式：フィードラー値 ≤ 点連結度

assert round(res["線が１本"][0][1], 3) == 0.354
assert round(res["線が２本"][0][1], 3) == 0.764
assert abs(res["線が２本"][0][1] - (3 - np.sqrt(5))) < 1e-12      # ２本のときは 3 − √5 になる
assert len(res["線が１本"][2]) == 1 and len(res["線が２本"][2]) == 2
print("フィードラー値は切れにくさの目安。最小カットの本数そのものではない"
      f"（１本 → {res['線が１本'][0][1]:.3f}、２本 → {res['線が２本'][0][1]:.3f}）")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
pos = {0: (1, 0.5), 1: (1, -0.5), 2: (0, 0.5), 3: (0, -0.5), 4: (2.2, 0.5), 5: (2.2, -0.5), 6: (3.2, 0.5), 7: (3.2, -0.5)}
for ax, (name, G) in zip(axes, cases.items()):
    w, f, cut = res[name]
    cutset = {tuple(sorted(e)) for e in cut}
    ec = ["#c53030" if tuple(sorted(e)) in cutset else "#a0aec0" for e in G.edges()]
    wd = [3.2 if tuple(sorted(e)) in cutset else 1.3 for e in G.edges()]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=ec, width=wd)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=["#3182ce" if x < 0 else "#dd6b20" for x in f],
                           node_size=420, edgecolors="#1a202c")
    ax.set_title(f"{name}：フィードラー値 {w[1]:.3f}、最小カット {len(cut)} 本", fontsize=10)
    ax.text(0.5, -1.0, "ロンドン本社", ha="center", fontsize=9)
    ax.text(2.7, -1.0, "社外のデータセンター", ha="center", fontsize=9)
    ax.set_xlim(-0.4, 3.6); ax.set_ylim(-1.2, 0.9); ax.axis("off")
fig.suptitle("赤い線が最小カット。点の色は、フィードラーベクトルの符号", fontsize=9, y=0.02)
save(fig, "cr_py03_fiedler_mincut.jpg")
