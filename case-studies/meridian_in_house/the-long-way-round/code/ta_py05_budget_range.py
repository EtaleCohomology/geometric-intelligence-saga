# -*- coding: utf-8 -*-
"""第2章「幅のある予算」：ドライバーから組む売上の幅（P10・P50・P90）。
本文の数（P10 880、P50 1,000、P90 1,100 億円）に近い形を、架空の数量・単価・為替の幅から作る例。"""
import numpy as np

rng = np.random.default_rng(39)
n = 200_000
volume = rng.normal(1.0, 0.06, n)                   # 数量（基準を 1）
price = rng.normal(1.0, 0.02, n)                    # 単価（基準を 1）
fx = np.exp(rng.normal(0.0, 0.06, n))               # 為替（基準を 1）
shock = np.where(rng.random(n) < 0.16, rng.uniform(0.80, 0.95, n), 1.0)  # まれな需要の落ち込み（下に長い裾）
raw = volume * price * (0.4 + 0.6 * fx) * shock
sales = raw / np.median(raw) * 1000                 # 真ん中を 1,000 億円にそろえる

p10, p50, p90 = np.percentile(sales, [10, 50, 90])
print(f"P10 {p10:.0f}  P50 {p50:.0f}  P90 {p90:.0f}（億円）")
print(f"下の幅 {p50-p10:.0f}、上の幅 {p90-p50:.0f} → 下に外れる幅のほうが大きい")
for q, name in [(1, "100 年に１度に近い悪い年（P1）"), (0.1, "1,000 年に１度に近い悪い年（P0.1）")]:
    print(f"{name}: {np.percentile(sales, q):.0f}")
print("FP&A は真ん中（P50 のまわり）を、ERM は遠い端（P1、P0.1）を、同じ分布から読む")
