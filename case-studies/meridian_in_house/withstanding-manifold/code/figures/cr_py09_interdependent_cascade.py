"""『持ちこたえる多様体』第8章：頼り合う電力網と通信網で、故障が連鎖する模擬。

点が 10 個ずつある仮の網（電力網の点＝変電所、通信網の点＝通信局）。同じ番号の変電所と通信局が相方。
決まり１：変電所は相方の通信局から指令を受けないと動けない。通信局は相方の変電所から電気をもらわないと動けない。
決まり２：どの点も、自分がいる網で、いちばん大きくつながった塊に入っていないと動けない。
（Buldyrev ら、2010 年の模型を小さくしたもの。網の形は練習用に作った）
"""
import networkx as nx
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()

POWER = nx.Graph([(0, 1), (0, 4), (0, 6), (1, 4), (1, 9), (2, 3), (2, 6), (3, 5), (3, 9), (4, 6),
                  (4, 8), (5, 6), (6, 8), (7, 9)])
COMM = nx.Graph([(0, 2), (0, 3), (0, 4), (0, 7), (1, 2), (2, 3), (2, 5), (3, 4), (3, 9), (6, 7), (7, 8)])
COMM.add_nodes_from(range(10))
START = 3                                     # 最初に止まる変電所


def giant(G, alive):
    if not alive: return set()
    return set(max(nx.connected_components(G.subgraph(alive)), key=len))


# 電力網だけなら：どの変電所を１つ止めても、いちばん大きな塊に何個残るか
single = {v: len(giant(POWER, set(POWER) - {v})) for v in POWER}
print("電力網だけ：１つ止めたときに塊に残る数", single, "→ 最小", min(single.values()))
assert min(single.values()) >= 8

alive_p = giant(POWER, set(POWER) - {START})
alive_c = set(COMM)
stages = [("電力網", 9, len(alive_p))]
snap = [(set(alive_p), set(alive_c))]
turn = "通信網"
while True:
    if turn == "通信網":
        rest = alive_c & alive_p; g = giant(COMM, rest)
        stages.append(("通信網", len(rest), len(g))); alive_c = g
    else:
        rest = alive_p & alive_c; g = giant(POWER, rest)
        stages.append(("電力網", len(rest), len(g))); alive_p = g
    snap.append((set(alive_p), set(alive_c)))
    if alive_p == alive_c:                    # 動いている変電所と通信局が、すべて相方どうしでそろった
        break
    turn = "電力網" if turn == "通信網" else "通信網"

for i, (net, rest, ok) in enumerate(stages, 1):
    print(f"{i}段目：{net}　残り {rest}、切り離されて {rest - ok}、動いている {ok}")
print(f"最後に動いているのは、変電所 {sorted(alive_p)}、通信局 {sorted(alive_c)}（10 か所のうち {10 - len(alive_p)} か所が止まった）")
assert [(r, o) for _, r, o in stages] == [(9, 9), (9, 8), (8, 7), (7, 5), (5, 3), (3, 2), (2, 2)]

# 図：上下２枚の網と、最初・途中・最後の様子
posP = nx.circular_layout(POWER)
fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
for ax, (k, title) in zip(axes, [(0, "1段目：変電所が１つ止まる"), (3, "4段目：止まった点が往復する"), (len(snap) - 1, "7段目：連鎖が止まる")]):
    ap, ac = snap[k]
    for G, dy, alive, lab in [(POWER, 1.6, ap, "電力網"), (COMM, -1.6, ac, "通信網")]:
        pos = {v: (posP[v][0], posP[v][1] * 0.55 + dy) for v in G}
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#cbd5e0", width=1)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=150,
                               node_color=["#3182ce" if v in alive else "#e53e3e" for v in G], edgecolors="#1a202c")
        ax.text(-1.75, dy, lab, fontsize=9, va="center")
    for v in range(10):
        ax.plot([posP[v][0], posP[v][0]], [posP[v][1] * 0.55 + 1.6, posP[v][1] * 0.55 - 1.6],
                color="#a0aec0", lw=0.5, ls=":")
    ax.set_title(f"{title}\n動いている点：電力網 {len(ap)}、通信網 {len(ac)}", fontsize=9)
    ax.set_xlim(-1.9, 1.2); ax.set_ylim(-2.4, 2.4); ax.axis("off")
fig.suptitle("青：動いている点　赤：止まった点　点線：相方どうしの縦の線（練習用の仮の網）", fontsize=9, y=0.03)
save(fig, "cr_py09_interdependent_cascade.jpg")
