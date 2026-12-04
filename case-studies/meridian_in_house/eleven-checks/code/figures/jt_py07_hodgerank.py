"""『十一の点検』第6章 表２：流れの分解（ホッジ分解、HodgeRank）。

２つずつの比較のデータを、一貫した順位で説明できる部分（勾配）と、輪になって回る部分に分ける。
例１：B は A より 2、C は B より 2、C は A より 1 よい。順位が一貫しているなら C は A より 4 よいはず。
      分けると、点数 A = 0、B = 1、C = 2 で説明できる部分と、三角形を 1 ずつ回る輪（じゃんけん）が残る。
例２：４つを輪の形にだけ比べた（対角線の比較がない）。三角形がないので、残りは「大きな輪」（調和の部分）。
"""
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()


def decompose(n, edges):
    B = np.zeros((len(edges), n)); f = np.array([w for _, _, w in edges], float)
    for k, (i, j, _) in enumerate(edges):
        B[k, i], B[k, j] = -1, 1                   # 辺 i→j の値 = j の点数 − i の点数
    s = np.linalg.lstsq(B, f, rcond=None)[0]
    s -= s[0]
    g = B @ s
    return s, g, f - g


s, g, r = decompose(3, [(0, 1, 2), (1, 2, 2), (0, 2, 1)])
print("例１ 点数（A, B, C）:", np.round(s, 3))
print("例１ 一貫した部分（A→B, B→C, A→C）:", np.round(g, 3))
print("例１ 残り:", np.round(r, 3))
assert np.allclose(s, [0, 1, 2]) and np.allclose(r, [1, 1, -1])
assert np.isclose(r[0] + r[1] - r[2], 3)           # A→B→C→A と回ると、1 ずつ、合計 3

s2, g2, r2 = decompose(4, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)])
print("例２ 点数:", np.round(s2, 3) + 0.0, " 残り（大きな輪）:", np.round(r2, 3))
assert np.allclose(g2, 0) and np.allclose(r2, 1)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
pos = {0: (0, 0), 1: (1, 0), 2: (0.5, 0.87)}
names = "ABC"
for ax, vals, title in [(axes[0], g, "一貫した順位の部分（点数 0, 1, 2）"), (axes[1], r, "残り：三角形を 1 ずつ回る輪")]:
    for (i, j, _), v in zip([(0, 1, 0), (1, 2, 0), (0, 2, 0)], vals):
        a, b = (pos[i], pos[j]) if v >= 0 else (pos[j], pos[i])
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=1.5 + abs(v), color="#2b7bb9"))
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.04, f"{abs(v):.0f}", ha="center")
    for i, (x, y) in pos.items():
        ax.scatter([x], [y], s=500, color="#e8eef5", edgecolor="#173a5e", zorder=3)
        ax.text(x, y, names[i], ha="center", va="center", zorder=4)
    ax.set_xlim(-0.3, 1.3); ax.set_ylim(-0.3, 1.15); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title)
save(fig, "jt_py07_hodgerank.jpg")
