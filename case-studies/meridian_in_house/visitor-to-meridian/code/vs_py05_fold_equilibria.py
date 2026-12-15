# -*- coding: utf-8 -*-
"""第4章：均衡が、条件の線を越えると消える（折れ目、サドル・ノード分岐）。

いちばん簡単なモデル：状態 x が dx/dt = r − x² にしたがって動く。
  r > 0 のとき、均衡は x = +√r（安定）と x = −√r（不安定）の２つ。
  r = 0 で２つがぶつかり、r < 0 では均衡がなくなる。
もう一歩：dx/dt = −(x³ − a x − b) では、均衡の数が１つか３つかが、
判別式 Δ = 4a³ − 27b² の符号で決まる（Δ > 0 なら３つ）。
長谷部さんの「崩壊の境目そのものを、方程式で書けることがある」のいちばん小さな例である。
"""
import numpy as np

print("dx/dt = r − x² の均衡")
for r in [0.25, 0.04, 0.0, -0.04]:
    if r > 0:
        print(f"  r = {r:+.2f}：均衡 {np.sqrt(r):+.2f}（安定）と {-np.sqrt(r):+.2f}（不安定）。"
              f"安定な均衡に戻る速さ = {2*np.sqrt(r):.2f}")
    elif r == 0:
        print(f"  r = {r:+.2f}：均衡は１つ（x = 0）。戻る速さ = 0（臨界）")
    else:
        print(f"  r = {r:+.2f}：均衡なし")

print("\ndx/dt = −(x³ − a x − b) の均衡の数と判別式")
a = 1.0
for b in [0.0, 0.3, 0.38, 0.40, 0.6]:
    roots = np.roots([1, 0, -a, -b])
    real = sorted(float(rt.real) for rt in roots if abs(rt.imag) < 1e-9)
    disc = 4 * a**3 - 27 * b**2
    print(f"  a = {a}, b = {b:.2f}：判別式 = {disc:+.3f}、均衡の数 = {len(real)}、均衡 = {[round(v, 3) for v in real]}")
print("  境目は 4a³ = 27b²（a = 1 なら b = ±", round(np.sqrt(4/27), 4), "）")

# 本文の数の確認
assert abs(np.sqrt(4/27) - 0.3849) < 1e-4
print("本文の数と一致しました")
