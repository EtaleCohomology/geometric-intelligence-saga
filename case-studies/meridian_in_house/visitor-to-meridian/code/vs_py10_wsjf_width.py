# -*- coding: utf-8 -*-
"""第4章、第5章：WSJF の順番と、幅の伝わり方。

WSJF = （仕事の価値 + 急ぐ度合い + リスクを減らす度合い）÷ 仕事の大きさ
経営陣のリスクの認識が変わると、「リスクを減らす度合い」の項が動き、順番が組み替わる。
幅のある数で動かしたとき、上位５つのうち、順番が入れ替わりうる仕事がいくつあるかを数える。
数はすべて架空である（物語の「上位５つのうち２つ」を架空の数で再現した例）。
"""
import numpy as np

jobs = ["A", "B", "C", "D", "E", "F", "G"]
value = np.array([8, 5, 13, 3, 8, 5, 2], float)
urgency = np.array([5, 8, 3, 8, 2, 3, 1], float)
risk = np.array([2, 3, 1, 8, 5, 1, 1], float)
size = np.array([5, 3, 8, 5, 3, 2, 1], float)

def order(risk_term):
    w = (value + urgency + risk_term) / size
    return [jobs[i] for i in np.argsort(-w)], w

base, w0 = order(risk)
print("いまの順番:", base, np.round(np.sort(w0)[::-1], 2))

# 経営陣のリスクの認識が変わり、リスクの項が動く。動く量には幅がある（中央の値と 10〜90％の幅）
rng = np.random.default_rng(3)
shift_mid = np.array([0, 0, 0, 4, 6, 0, 0], float)     # D と E のリスクの項が大きくなる
shift_sd = shift_mid * 0.1
top5_sets = []
for _ in range(10_000):
    r = risk + shift_mid + shift_sd * rng.standard_normal(len(jobs))
    top5_sets.append(tuple(order(r)[0][:5]))
mid_order, _ = order(risk + shift_mid)
print("リスクの項が動いたあとの順番（中央の値）:", mid_order)
# 上位５つの中で、ほかの仕事と順番が入れ替わりうる仕事
positions = {j: set() for j in jobs}
for t in top5_sets:
    for k, j in enumerate(t):
        positions[j].add(k)
movers = [j for j in mid_order[:5] if len(positions[j]) > 1]
print("上位５つのうち、幅の中で順番が入れ替わりうる仕事:", movers, "（", len(movers), "つ ）")

# 幅の伝わり方：地形の幅（標準偏差）を傾き 1.5 の翻訳で金額に移すと、幅も 1.5 倍になる
terrain_sd = 0.10
slope = 1.5
print("地形の幅 =", terrain_sd, "→ 金額の幅 =", slope * terrain_sd, "（傾きが１倍半なら、幅も１倍半）")

# 本文の数の確認
assert len(movers) == 2
print("本文の数と一致しました")
