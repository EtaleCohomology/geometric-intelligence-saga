# -*- coding: utf-8 -*-
"""第1章：変化の率を「２つの数の平均」で割るべきところを「和」で割ると、
変化の率が半分になり、それをもとにした値動きの大きさと VaR も半分に見える。

JP モルガン・チェースの内部調査チームの報告書（2013年１月）が指摘した誤りの形を
架空の数で再現する。
"""
import numpy as np

old, new = 100.0, 110.0
by_average = (new - old) / ((new + old) / 2)
by_sum = (new - old) / (new + old)
print("平均で割った変化の率 =", round(by_average, 4))
print("和で割った変化の率   =", round(by_sum, 4), "（比 =", round(by_sum / by_average, 3), "）")

# 変化の率の列から値動きの大きさ（標準偏差）を計算し、99％の VaR を比べる（正規分布の近似）
rng = np.random.default_rng(1)
levels = 100 * np.exp(np.cumsum(0.02 * rng.standard_normal(251)))
o, n = levels[:-1], levels[1:]
r_avg = (n - o) / ((n + o) / 2)
r_sum = (n - o) / (n + o)
z99 = 2.326
position = 1_000_000_000          # 架空の持ち高（10億）
var_avg = z99 * r_avg.std() * position
var_sum = z99 * r_sum.std() * position
print("正しい式の VaR（99％、１日）=", f"{var_avg:,.0f}")
print("誤った式の VaR（99％、１日）=", f"{var_sum:,.0f}", "（比 =", round(var_sum / var_avg, 3), "）")

# 本文の数の確認
assert abs(by_sum / by_average - 0.5) < 1e-12
print("本文の数と一致しました")
