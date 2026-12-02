"""『持ちこたえる多様体』第6章・第7章：メンガーの定理で、記録が届く道の数を数える。

記録の出どころから SIEM まで、途中の点を共有しない道が何本あるか（局所的な点連結度）を、
中継の仕組みが１つのときと、２つにしたときで比べる。図は架空のものである。
"""
import networkx as nx
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()


def build(two_relays):
    G = nx.Graph()
    G.add_edges_from([("社内のシステム", "中継１"), ("中継１", "SIEM"),
                      ("ファイアウォール", "SIEM"), ("認証サービス", "SIEM")])
    if two_relays:
        G.add_edges_from([("社内のシステム", "中継２"), ("中継２", "SIEM")])
    return G


for two in (False, True):
    G = build(two)
    k = nx.node_connectivity(G, "社内のシステム", "SIEM")
    paths = list(nx.node_disjoint_paths(G, "社内のシステム", "SIEM"))
    cut = nx.minimum_node_cut(G, "社内のシステム", "SIEM")
    print(f"中継の仕組み {'２つ' if two else '１つ'}：点を共有しない道 {k} 本 {paths}、"
          f"切り離すのに取り除く点の最少 {len(cut)} 個 {sorted(cut)}")
    assert k == len(paths) == len(cut)          # メンガーの定理：道の最大本数 = 切り離す点の最少個数
    assert k == (2 if two else 1)

# 中継１が止まったとき、社内のシステムの記録が SIEM に届くか
for two in (False, True):
    G = build(two); G.remove_node("中継１")
    ok = nx.has_path(G, "社内のシステム", "SIEM")
    print(f"中継の仕組み {'２つ' if two else '１つ'}で中継１が止まると：記録は {'届く' if ok else '届かない'}")
    assert ok == two

pos = {"社内のシステム": (0, 0), "中継１": (1, 0.45), "中継２": (1, -0.45), "SIEM": (2, 0),
       "ファイアウォール": (2.9, 0.6), "認証サービス": (2.9, -0.6)}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, two in zip(axes, (False, True)):
    G = build(two)
    paths = list(nx.node_disjoint_paths(G, "社内のシステム", "SIEM"))
    col = ["#2b6cb0", "#2f855a"]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#bbb", width=1.2)
    for p, c in zip(paths, col):
        nx.draw_networkx_edges(G, pos, edgelist=list(zip(p, p[1:])), ax=ax, edge_color=c, width=3.2)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#f7fafc", edgecolors="#2d3748", node_size=1500)
    for n, (x, y) in pos.items():
        if n in G:
            ax.text(x, y, n, ha="center", va="center", fontsize=7.5)
    ax.set_title(f"中継の仕組みが{'２つ' if two else '１つ'}：点を共有しない道 {len(paths)} 本", fontsize=10)
    ax.set_xlim(-0.5, 3.4); ax.set_ylim(-0.95, 0.95); ax.axis("off")
save(fig, "cr_py02_menger_paths.jpg")
