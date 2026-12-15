# -*- coding: utf-8 -*-
"""第2章：一周したときのずれ（離散的なホロノミー）を倍率の対数の和で測る。

カイトのホワイトボードの例：
  リスク管理部のルール：リスクの指標が１％上がると、経済資本は１％増える（倍率 1.0）
  財務部のルール：経済資本の動きから、リスクの指標の動きを読み戻すとき、倍率は 0.5
一周した倍率が１なら、対数の和は０。０でなければ、翻訳のルールが食い違っている。
数はすべて物語の中の架空の数である。
"""
import math

def loop_discrepancy(multipliers):
    """倍率の列を受け取り、一周の倍率と、対数の和を返す。"""
    product = 1.0
    log_sum = 0.0
    for m in multipliers:
        product *= m
        log_sum += math.log(m)
    return product, log_sum

# 物語の例（２段の輪）
prod, s = loop_discrepancy([1.0, 0.5])
print("物語の例：一周した倍率 =", prod, "、対数の和 =", round(s, 3))

# 翻訳のルールがそろっている例
prod, s = loop_discrepancy([1.0, 1.0])
print("ルールがそろっている例：一周した倍率 =", prod, "、対数の和 =", round(s, 3))

# 長い輪の例（リスクの指標 → 経済資本 → RAROC → 対策の判断 → リスクの指標）
# 架空の倍率。段階ごとの対数を足せば、輪が長くても同じように測れる
steps = {"リスクの指標→経済資本": 1.0,
         "経済資本→RAROC": 0.8,
         "RAROC→対策の判断": 1.25,
         "対策の判断→リスクの指標": 0.9}
prod, s = loop_discrepancy(steps.values())
for k, v in steps.items():
    print(f"  {k}: 倍率 {v}、対数 {math.log(v):+.3f}")
print("長い輪：一周した倍率 =", round(prod, 3), "、対数の和 =", round(s, 3))

# 本文の数の確認
assert round(loop_discrepancy([1.0, 0.5])[1], 3) == -0.693
print("本文の数と一致しました")
