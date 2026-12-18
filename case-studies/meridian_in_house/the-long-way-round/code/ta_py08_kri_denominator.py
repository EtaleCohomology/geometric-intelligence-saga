# -*- coding: utf-8 -*-
"""第2章「何も言わない人」：KRI（為替予約で守っている割合）の分母が部署ごとに違うと、信号の色が分かれる。
本文には数がないので、説明のための架空の数を置く（単位：億円）。"""

hedged = 330.0                          # 為替予約の額
plans = {"ERM（古い計画のドル建ての売上）": 600.0, "FP&A（見直した新しい計画）": 700.0}

def signal(ratio):
    if ratio < 0.30:
        return "赤"
    if ratio < 0.50:
        return "黄色"
    return "緑"

for name, usd_sales in plans.items():
    ratio = hedged / usd_sales
    print(f"{name}: {hedged:.0f} ÷ {usd_sales:.0f} = {ratio*100:.1f}% → {signal(ratio)}")
print("同じ予約の額でも、分母が違えば割合は違う。型（単位と期間）はどちらも合っている")
