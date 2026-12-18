# -*- coding: utf-8 -*-
"""第3章とまえがき：VaR が言うことと言わないこと、裾の太さ（第6章のリンの問い）。数は架空。"""
import numpy as np

rng = np.random.default_rng(1994)
n = 1_000_000
sd = 1.0
normal = rng.normal(0, sd, n)
df = 3
t = rng.standard_t(df, n) * sd / np.sqrt(df / (df - 2))   # 同じ標準偏差にそろえた t 分布（裾が太い）

for name, x in [("正規分布（裾が細い）", normal), ("t 分布、自由度 3（裾が太い）", t)]:
    loss = -x
    var99 = np.percentile(loss, 99)
    es99 = loss[loss >= var99].mean()          # VaR を超えた日の平均の損失（期待ショートフォール）
    worst = np.percentile(loss, 99.99)
    print(f"{name}: 99% VaR {var99:.2f}  VaR を超えた日の平均 {es99:.2f}  10,000日に１度 {worst:.2f}")
print("VaR が言うのは『100 日のうち 99 日は、損失がこの額を超えない』ことだけ。残りの１日の大きさは、分布の裾で大きく違う")

# 10 日間の VaR を１日の VaR から √10 倍で出す近似（値動きが日ごとに独立で同じ分布という前提つき）
print(f"\n１日の 99% VaR を {np.percentile(-normal,99):.2f} とすると、10 日間は約 {np.percentile(-normal,99)*np.sqrt(10):.2f}（√10 倍の近似）")
