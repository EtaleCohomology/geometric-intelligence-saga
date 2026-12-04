"""『十一の点検』第1章：グラフ・ラプラシアン L = D − A と、固有値０の固有ベクトル。

1) どの行も足すと０になるので、全部の成分が１のベクトルは、固有値０の固有ベクトルになる。
2) 網の目がばらばらの島に分かれていると、固有値０は島の数だけ出る（11の点検の５「島の数」）。
3) 輪の形の網の目を、２番目と３番目の固有ベクトルで並べると、円になる（スペクトル埋め込み）。
   １番目（固有値０）の固有ベクトルは定数なので、座標として何も区別しない。
"""
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()


def laplacian(G):
    A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    D = np.diag(A.sum(axis=1))
    return D - A


# 1) 輪の形の網の目（点 12 個）
n = 12
G = nx.cycle_graph(n)
L = laplacian(G)
assert np.allclose(L.sum(axis=1), 0)                 # どの行も、足すと０
vals, vecs = np.linalg.eigh(L)
print("輪の網の目の固有値（小さい順）:", np.round(vals, 4))
assert abs(vals[0]) < 1e-10                          # いちばん小さい固有値は０
v1 = vecs[:, 0]
assert np.allclose(v1, v1[0])                        # その固有ベクトルは定数
print("１番目の固有ベクトル（定数）:", np.round(v1, 4))

# 2) ２つの島に分かれた網の目
H = nx.disjoint_union(nx.cycle_graph(6), nx.path_graph(5))
hv = np.linalg.eigvalsh(laplacian(H))
zeros = int(np.sum(np.abs(hv) < 1e-10))
print("２つの島の網の目の、固有値０の数:", zeros)
assert zeros == nx.number_connected_components(H) == 2

# 3) スペクトル埋め込み：２番目と３番目の固有ベクトル
x, y = vecs[:, 1], vecs[:, 2]
r = np.sqrt(x ** 2 + y ** 2)
print("２番目・３番目で並べた点の、原点からの距離:", np.round(r, 4))
assert np.allclose(r, r[0])                          # どの点も同じ半径：円の上に並ぶ

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
ax = axes[0]
ax.plot(range(n), v1, "o-", color="#888")
ax.set_ylim(-0.6, 0.6)
ax.set_title("１番目の固有ベクトル（固有値０）：どの点も同じ値")
ax.set_xlabel("網の目の点の番号")
ax.set_ylabel("固有ベクトルの値")
ax = axes[1]
ax.plot(np.append(x, x[0]), np.append(y, y[0]), "-", color="#bbb")
ax.scatter(x, y, color="#2b7bb9", zorder=3)
for i in range(n):
    ax.annotate(str(i), (x[i], y[i]), textcoords="offset points", xytext=(4, 4), fontsize=8)
ax.set_aspect("equal")
ax.set_title("２番目と３番目の固有ベクトルで並べると、輪が円になる")
fig.tight_layout()
save(fig, "jt_py01_graph_laplacian.jpg")
