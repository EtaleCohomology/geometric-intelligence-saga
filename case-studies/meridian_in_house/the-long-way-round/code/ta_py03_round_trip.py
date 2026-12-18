# -*- coding: utf-8 -*-
"""第2章と第4章：一周の点検（ホロノミー）
翻訳の倍率＝「リスクの指標が 1% 上がったら、経済資本は何% 増えるか」。一周して掛け合わせた倍率が１なら、前提はそろっている。"""
import math

def loop_product(ratios):
    p = 1.0
    for r in ratios:
        p *= r
    return p

# 第2章：ERM → FP&A の行きは 1.0、FP&A → ERM の帰りは 0.5
two = [1.0, 0.5]
p = loop_product(two)
print(f"２つの部署の一周: 1.0 × 0.5 = {p}  → {'そろっている' if abs(p-1) < 1e-9 else '食い違いがある'}")
print(f"対数で見たずれ log(0.5) = {math.log(p):.3f}（０ならずれなし。輪が長くても足し算で測れる）")

# 第4章：リンの３つの丸（リスク管理部 → 財務部 → 事業部 → リスク管理部）。倍率は架空の数
three = {"リスク管理部→財務部": 1.0, "財務部→事業部": 0.8, "事業部→リスク管理部": 1.25}
p3 = loop_product(three.values())
print("\n３つの部署の一周:", " × ".join(f"{v}" for v in three.values()), f"= {p3:.3f}")
three["財務部→事業部"] = 0.5
p3b = loop_product(three.values())
print("財務部→事業部を 0.5 に変えると:", f"{p3b:.3f}  → 食い違いがある")

# 第5章：一周の倍率が、ある日、急に変わったことを見張る（橘の講義）
history = [1.00, 1.00, 1.01, 0.99, 1.00, 0.50, 0.50]
for day, v in enumerate(history, 1):
    flag = "  ← 変わった。SIEM に送り、３つの部署で見る" if abs(math.log(v)) > 0.05 else ""
    print(f"{day}日目: 一周の倍率 {v:.2f}{flag}")

# 本文の数の確認
assert loop_product([1.0, 0.5]) == 0.5
print("本文の数と一致しました")
