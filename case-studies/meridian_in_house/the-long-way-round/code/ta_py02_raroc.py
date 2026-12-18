# -*- coding: utf-8 -*-
"""第1章と第2章：リスク考慮後収益率（RAROC）＝（利益の期待値 − 期待損失）÷ 経済資本（単位：億円）"""

def raroc(expected_profit, expected_loss, economic_capital):
    return (expected_profit - expected_loss) / economic_capital

print("第1章：来年１年の数")
for name, ep, el, ec in [("A", 6.0, 1.0, 40.0), ("B", 4.5, 0.5, 20.0)]:
    r = raroc(ep, el, ec)
    print(f"事業 {name}: ({ep} - {el}) / {ec} = {r*100:.1f}%  株主資本コスト 10% を上回るか: {r > 0.10}")

print("\n第2章「三角形」：分母の前提が部署ごとに違うと、同じ事業の数が分かれる")
numerator, capital = 12.0, 100.0
shock = 0.10                      # リスクの指標が 10% 上がる
for dept, elasticity in [("ERM（1% につき 1%）", 1.0), ("FP&A（1% につき 0.5%）", 0.5)]:
    new_cap = capital * (1 + elasticity * shock)
    r = numerator / new_cap
    print(f"{dept}: 経済資本 {new_cap:.0f} 億円, RAROC {r*100:.1f}%, 株主資本コスト 11% なら {'続ける' if r > 0.11 else '見直す'}")

print("\n第6章：分子の定義の違い（架空の数）")
ep, el, ec, ke = 6.0, 1.0, 40.0, 0.10
a = (ep - el) / ec
b = (ep - el - ke * ec) / ec       # 資本のコストまで分子で差し引く形
print(f"形１（期待損失まで引く）: {a*100:.1f}%  → 株主資本コスト {ke*100:.0f}% と比べる")
print(f"形２（資本のコストまで引く）: {b*100:.1f}%  → 0 と比べる")
print("同じ事業でも、分子の中身が違えば数が違う。名前ではなく中身をそろえて比べる")

# 本文の数の確認
assert raroc(6, 1, 40) == 0.125 and raroc(4.5, 0.5, 20) == 0.20
assert round(12 / 110 * 100, 1) == 10.9 and round(12 / 105 * 100, 1) == 11.4
print("本文の数と一致しました")
