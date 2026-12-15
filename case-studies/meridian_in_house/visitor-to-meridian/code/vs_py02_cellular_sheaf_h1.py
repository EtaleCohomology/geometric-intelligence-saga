# -*- coding: utf-8 -*-
"""第2章、第4章：点と線の網の上で、翻訳の食い違いがどの輪に残るかを調べる。

いちばん簡単なセルラー層（点の上の値は１つの数、線の上の翻訳は倍率）を考える。
倍率の対数をとると、各線の上の値は「対数の差」になる。
各点に「対数の水準」を置いて、すべての線の値を説明できるなら、食い違いはない。
説明しきれずに残る部分が、１次のコホモロジーの代表（輪の上の食い違い）である。
数はすべて架空である。
"""
import numpy as np

nodes = ["リスクの指標", "経済資本", "RAROC", "対策の判断", "Scrum のチーム"]
# (始点, 終点, 倍率)。倍率は「始点が１％動くと、終点は何％動くか」の架空の数
edges = [(0, 1, 1.0),   # リスク管理部のルール
         (1, 2, 0.8),
         (2, 3, 1.25),
         (3, 0, 1.0),
         (1, 0, 2.0),   # 財務部の読み戻し（1/0.5）。0 → 1 → 0 の輪で食い違う
         (3, 4, 1.0),   # 経営の判断を現場の優先順位へ
         (4, 2, 0.8)]   # 現場からの報告を RAROC へ

V, E = len(nodes), len(edges)
B = np.zeros((E, V))             # 線と点の接続の行列（余境界作用素）
c = np.zeros(E)                  # 線の上の値（倍率の対数）
for k, (i, j, m) in enumerate(edges):
    B[k, i], B[k, j] = -1.0, 1.0
    c[k] = np.log(m)

# 点の上の水準 x を選んで、B x を c にできるだけ近づける（最小二乗）
x, *_ = np.linalg.lstsq(B, c, rcond=None)
residual = c - B @ x             # 説明しきれずに残る部分

rank = np.linalg.matrix_rank(B)
print("点の数 =", V, "、線の数 =", E)
print("独立な輪の数（１次のコホモロジーの次元）=", E - rank)
print("残った食い違いの大きさ =", round(float(np.linalg.norm(residual)), 3))
for (i, j, m), r in zip(edges, residual):
    print(f"  {nodes[i]} → {nodes[j]}（倍率 {m}）：残り {r:+.3f}")

# 財務部の読み戻しをリスク管理部のルールにそろえると、食い違いは消える
edges_fixed = [(i, j, (1.0 if (i, j) == (1, 0) else m)) for i, j, m in edges]
c2 = np.array([np.log(m) for _, _, m in edges_fixed])
x2, *_ = np.linalg.lstsq(B, c2, rcond=None)
print("ルールをそろえたあとの食い違いの大きさ =", round(float(np.linalg.norm(c2 - B @ x2)), 3))
