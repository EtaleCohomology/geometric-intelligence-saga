# -*- coding: utf-8 -*-
"""第1章「数字で比べる」：事業 A と事業 B の IRR と NPV（単位：億円）
いま 50 億円を投じ、5 年間、毎年同じ額の現金が入る。資本コストは 8%。数は説明のための架空の数。"""

def npv(rate, cashflows):
    return sum(cf / (1 + rate) ** t for t, cf in enumerate(cashflows))

def irr(cashflows, lo=-0.99, hi=1.0, tol=1e-12):
    # NPV が 0 になる割引率を二分法で探す（ふつうの形の事業なら答えは１つ）
    f_lo = npv(lo, cashflows)
    for _ in range(300):
        mid = (lo + hi) / 2
        f_mid = npv(mid, cashflows)
        if (f_mid > 0) == (f_lo > 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2

projects = {
    "A（海外の新しい市場）": [-50] + [15.0] * 5,
    "B（国内の工場の建て替え）": [-50] + [13.5] * 5,
}
cost_of_capital = 0.08

print("事業 | IRR | NPV（8%、億円）")
for name, cf in projects.items():
    print(f"{name} | {irr(cf)*100:.1f}% | {npv(cost_of_capital, cf):.1f}")

# IRR の順と NPV の順が入れ替わる例（大きさの違う２つの事業）
small = [-10, 6, 6]          # 小さくて回収が早い
large = [-100, 40, 40, 40]   # 大きくて長い
print("\n大きさの違う２つの事業（資本コスト 8%）")
for name, cf in [("小さい事業", small), ("大きい事業", large)]:
    print(f"{name}: IRR {irr(cf)*100:.1f}%  NPV {npv(cost_of_capital, cf):.2f}")
print("→ IRR は小さい事業が高く、NPV は大きい事業が大きい。１つを選ぶなら NPV で比べる")

# お金の出入りの向きが２度入れ替わると、IRR が２つ出ることがある
cf = [-100, 230, -132]
roots = []
for g in [x / 1000 for x in range(-500, 1000)]:
    a, b = npv(g, cf), npv(g + 0.001, cf)
    if a == 0 or (a > 0) != (b > 0):
        roots.append(round(irr(cf, g, g + 0.001) * 100, 1))
print("\n向きが２度入れ替わる事業 -100, +230, -132 の IRR:", roots, "%")

# 本文の数の確認
A, B = projects["A（海外の新しい市場）"], projects["B（国内の工場の建て替え）"]
assert round(irr(A) * 100, 1) == 15.2 and round(irr(B) * 100, 1) == 10.9
assert round(npv(0.08, A), 1) == 9.9 and round(npv(0.08, B), 1) == 3.9
print("本文の数と一致しました")
