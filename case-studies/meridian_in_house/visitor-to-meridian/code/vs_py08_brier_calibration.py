# -*- coding: utf-8 -*-
"""第5章：ブライアスコアと較正。

「可能性が高い」として 0.7 と予測した出来事が 10 件あり、７件が起きた例。
ブライアスコア = (予測した確率 − 結果)² の平均。結果は、起きたら１、起きなかったら０。
"""
import numpy as np

p = np.full(10, 0.7)
outcome = np.array([1] * 7 + [0] * 3)
terms = (p - outcome) ** 2
print("起きた７件の項 =", round((0.7 - 1) ** 2, 2), "× 7 =", round(7 * (0.7 - 1) ** 2, 2))
print("起きなかった３件の項 =", round((0.7 - 0) ** 2, 2), "× 3 =", round(3 * (0.7 - 0) ** 2, 2))
print("和 =", round(terms.sum(), 2), "、ブライアスコア =", round(terms.mean(), 2))
print("較正：0.7 と言った出来事のうち、実際に起きた割合 =", outcome.mean())

# 同じ 10 件で、0.9 と言っていたら（言い過ぎ）、0.5 と言っていたら（言わなさ過ぎ）
for q in [0.9, 0.5]:
    print(f"0.7 ではなく {q} と言っていたら：ブライアスコア =", round(((q - outcome) ** 2).mean(), 2))

# 本文の数の確認
assert round(terms.sum(), 2) == 2.10 and round(terms.mean(), 2) == 0.21
print("本文の数と一致しました")
