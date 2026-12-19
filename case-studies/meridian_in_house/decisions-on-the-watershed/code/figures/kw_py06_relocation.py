# 為替と工場の場所：行きと帰りで、工場を動かす為替の水準が違う
# 数は説明のための架空のもの。計算は、考え方を見せるために単純にしてある
#   国内で作るときの年の利益 − タイで作るときの年の利益 ＝ 2 ×（為替 − 140）億円
#   工場を移す費用：300億円（戻すときも同じ）。10年で割って、年30億円とみなす
#   年の利益の差が、年30億円を超えたときだけ、工場を動かす
def diff(rate):
    return 2 * (rate - 140)

MOVE = 300 / 10
path = list(range(150, 99, -5)) + list(range(105, 151, 5))
place = "日本"
for rate in path:
    if place == "日本" and -diff(rate) > MOVE:
        place = "タイ"
        print(f"1ドル {rate} 円：タイへ移す")
    elif place == "タイ" and diff(rate) > MOVE:
        place = "日本"
        print(f"1ドル {rate} 円：日本へ戻す")
print("最後の為替:", path[-1], "円、工場:", place)
print("移転のしきい値:", 140 - MOVE / 2, "円（これより円高で移す）　回帰のしきい値:", 140 + MOVE / 2, "円（これより円安で戻す）")
assert place == "タイ"
