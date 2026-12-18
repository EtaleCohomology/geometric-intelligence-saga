# -*- coding: utf-8 -*-
"""第3章「VaR の届かないところ」：為替のストレステストを３表に流す（単位：億円。架空の見本の会社）"""

sales, usd_share, usd_cost, op_profit = 1000.0, 0.6, 300.0, 80.0
tax, dep, capex, repay, div, cash0, covenant = 0.30, 40.0, 60.0, 30.0, 20.0, 120.0, 50.0

def run(usd_factor):
    usd_sales = sales * usd_share * usd_factor
    usd_costs = usd_cost * usd_factor
    op = op_profit - (sales * usd_share - usd_sales) + (usd_cost - usd_costs)
    ni = op * (1 - tax)                       # 利息は省き、営業利益に税をかける簡略の形
    cash = cash0 + ni + dep - capex - repay - div
    return usd_sales, usd_costs, op, ni, cash

for label, f in [("ふだん", 1.0), ("本文のシナリオ（ドル建ての額が２割減る）", 0.8)]:
    s, c, op, ni, cash = run(f)
    print(f"{label}: ドル建ての売上 {s:.0f}, ドル建ての原材料 {c:.0f}, 営業利益 {op:.0f}, 当期の利益 {ni:.0f}, 期末の現金 {cash:.0f}, 約束（{covenant:.0f}）までの余裕 {cash-covenant:.0f}")

# 「円が２割高くなる」の厳密な読み方：円の値打ちが 1.2 倍 → ドル建ての額は 1/1.2
s, c, op, ni, cash = run(1/1.2)
print(f"\n円の値打ちが２割上がる場合（÷1.2）: ドル建ての売上 {s:.0f}, 営業利益 {op:.0f}, 期末の現金 {cash:.0f}")
print("600 億円が 480 億円になるのは、ドルが円に対して２割安くなる場合の数")

# いまの為替の水準によって、同じ「２割の円高」の円の幅が違う（カイトの最後の言葉）
for rate in (90, 150):
    print(f"１ドル {rate} 円から２割の円高: {rate} → {rate/1.2:.1f} 円（{rate - rate/1.2:.1f} 円の動き）")

# 本文の数の確認
s, c, op, ni, cash = run(0.8)
assert (round(s), round(c), round(op), round(ni), round(cash)) == (480, 240, 20, 14, 64)
assert round(run(1.0)[4]) == 106 and round(cash - covenant) == 14
print("本文の数と一致しました")
