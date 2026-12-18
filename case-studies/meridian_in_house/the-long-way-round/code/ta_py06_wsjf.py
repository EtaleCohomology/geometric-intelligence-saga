# -*- coding: utf-8 -*-
"""第1章「カーヤルの講師」：WSJF ＝（仕事の価値 ＋ 急ぐ度合い ＋ リスクを減らす度合い）÷ 仕事の大きさ。
リスクの項の重みが変わると、承認を待たずに順番が少しだけ動く。点数は架空の相対の値。"""

backlog = [
    # 名前, 価値, 急ぐ度合い, リスクを減らす度合い, 大きさ
    ("新しい販路の画面", 8, 5, 1, 5),
    ("為替予約の割合の警報", 3, 3, 8, 3),
    ("月次の帳票の自動化", 5, 3, 2, 2),
    ("取引先の格付けの取り込み", 3, 2, 6, 3),
]

def ranking(risk_weight):
    rows = []
    for name, v, t, r, size in backlog:
        wsjf = (v + t + risk_weight * r) / size
        rows.append((wsjf, name))
    return sorted(rows, reverse=True)

for w in (1.0, 1.5):
    print(f"\nリスクの項の重み {w}")
    for i, (score, name) in enumerate(ranking(w), 1):
        print(f"  {i}. {name}  WSJF {score:.2f}")
print("\n式が動かした順番を、最後に確認するのは人（プロダクトオーナー）")
