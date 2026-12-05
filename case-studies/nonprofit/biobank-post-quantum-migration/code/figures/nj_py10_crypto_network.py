"""『二次元の影』第3章・第8章：暗号の網の目の、媒介中心性、切断点、移行の順番（架空の小さな例）。

本文の網の目（点 1,200 あまり、線 4,000 超）は架空。ここでは、同じ考え方を小さな架空の網の目で示す。
- 媒介中心性が高い点が、必ず切断点（取り除くと網の目が分かれる点）とは限らない
- 移行の作業の順序の決まりを、有向非巡回グラフにして、いちばん長い道（クリティカル・パス）を求める
"""
import networkx as nx
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
G = nx.Graph()
core = [f"中央{i}" for i in range(6)]
G.add_edges_from((core[i], core[j]) for i in range(6) for j in range(i + 1, 6) if (i + j) % 2 == 0 or j == i + 1)
for k in range(5):
    G.add_edge(f"端末{k}", core[k % 6]); G.add_edge(f"端末{k}", core[(k + 2) % 6])
# 忘れられた分析機器：外部の共同研究の相手と、中央の保管庫をつなぐ唯一の点
G.add_edge("分析機器", "中央0")
G.add_edges_from([("分析機器", "共同研究A"), ("共同研究A", "共同研究B"), ("共同研究B", "分析機器")])
bc = nx.betweenness_centrality(G)
top = sorted(bc, key=bc.get, reverse=True)[:4]
cuts = set(nx.articulation_points(G))
print("媒介中心性の上位：", [(v, round(bc[v], 3)) for v in top])
print("切断点：", sorted(cuts))
assert "分析機器" in cuts
assert any(v not in cuts for v in top)  # 媒介中心性が高くても、切断点でない点がある

D = nx.DiGraph()
tasks = {"洗い出し": 3, "分析機器を切り離す": 2, "迂回路を作る": 2, "証明書を替える": 4,
         "鍵の保管装置を更新": 5, "ハイブリッドに移す（ゲノム）": 6, "ハイブリッドに移す（診療）": 4, "検証": 2}
order = [("洗い出し", "迂回路を作る"), ("迂回路を作る", "分析機器を切り離す"), ("洗い出し", "証明書を替える"),
         ("証明書を替える", "鍵の保管装置を更新"), ("鍵の保管装置を更新", "ハイブリッドに移す（ゲノム）"),
         ("分析機器を切り離す", "ハイブリッドに移す（ゲノム）"), ("ハイブリッドに移す（ゲノム）", "ハイブリッドに移す（診療）"),
         ("ハイブリッドに移す（診療）", "検証")]
D.add_edges_from(order)
assert nx.is_directed_acyclic_graph(D)
finish = {}
for t in nx.topological_sort(D):
    finish[t] = tasks[t] + max((finish[u] for u in D.predecessors(t)), default=0)
end = max(finish, key=finish.get)
path = [end]
while list(D.predecessors(path[-1])):
    path.append(max(D.predecessors(path[-1]), key=finish.get))
path.reverse()
print("クリティカル・パス：", " → ".join(path), f"（{finish[end]} 週）")
assert finish[end] == 3 + 4 + 5 + 6 + 4 + 2

fig, ax = plt.subplots(figsize=(7.6, 5.0))
pos = nx.spring_layout(G, seed=4)
cols = ["#c0392b" if v in cuts else "#2b7bb9" for v in G]
sizes = [300 + 3000 * bc[v] for v in G]
nx.draw_networkx(G, pos, ax=ax, node_color=cols, node_size=sizes, font_size=7,
                 font_family=plt.rcParams["font.family"], edge_color="#bbb")
ax.set_title("点の大きさ＝媒介中心性、赤＝切断点（取り除くと網の目が分かれる点）", fontsize=10)
ax.axis("off")
save(fig, "nj_py10_crypto_network.jpg")
