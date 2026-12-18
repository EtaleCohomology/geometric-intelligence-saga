# -*- coding: utf-8 -*-
"""第6章「その日のうちに回す会社」：金額 × 損失率を足して、全社で同じ物差しでリスクの量を見る（単位：億円。架空の数）"""

exposures = [("取引先への貸し", 500, 0.01), ("別の国の事業への出資", 200, 0.05)]
total = sum(a * r for _, a, r in exposures)
for name, a, r in exposures:
    print(f"{name}: {a} × {r} = {a*r:g}")
print(f"合計: {total:g} 億円")

# 社内の格付けが下がって、損失率が上がったら
down = [("取引先への貸し", 500, 0.01), ("別の国の事業への出資", 200, 0.10)]
total2 = sum(a * r for _, a, r in down)
print(f"\n別の国の事業の格付けが下がり、損失率が 10% になると: {total2:g} 億円（{total2-total:+g}）")
print("四半期の締めを待たずに、事業の見直しや損失への備えの判断へ回す")

# 本文の数の確認
assert abs(total - 15) < 1e-9
print("本文の数と一致しました")
