# -*- coding: utf-8 -*-
"""第5章：区間スコア（グナイティングとラフテリー、2007年）で、幅の答え合わせをする。

80％の幅 [l, u] と実際の値 x に対して、
  点数 = (u − l) + (2/α)(l − x)・[x < l] + (2/α)(x − u)・[x > u]、α = 0.2
はみ出した分に 2/α = 10 倍の罰がつく。点数は小さいほど良い。
"""
def interval_score(l, u, x, alpha=0.2):
    s = u - l
    if x < l:
        s += (2 / alpha) * (l - x)
    if x > u:
        s += (2 / alpha) * (x - u)
    return s

cases = [("14〜45日と書き、実際は30日", 14, 45, 30),
         ("14〜45日と書き、実際は52日", 14, 45, 52),
         ("20〜30日と書き、実際は40日", 20, 30, 40)]
for name, l, u, x in cases:
    print(f"{name}：点数 = {interval_score(l, u, x):g}")
print("罰の倍率 2/α =", 2 / 0.2)

# 本文の数の確認
assert [interval_score(l, u, x) for _, l, u, x in cases] == [31, 101, 110]
print("本文の数と一致しました")
