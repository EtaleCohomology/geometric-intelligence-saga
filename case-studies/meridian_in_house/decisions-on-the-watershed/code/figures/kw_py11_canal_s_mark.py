# 運河のＳ字：来た道の印
# 為替の道筋をたどり、最後に越えたしきい値で工場の場所を決める（数は説明のための架空のもの）
def mark(path, relocate=125, return_=155, start="日本"):
    place = start
    for rate in path:
        if rate < relocate:      # 移転のしきい値より円高
            place = "タイ"
        elif rate > return_:     # 回帰のしきい値より円安
            place = "日本"
    return place

a = [150, 130, 110, 120, 140, 150]
b = [150, 130, 110, 120, 140, 160, 150]
print("道筋A", a, "→", mark(a))
print("道筋B", b, "→", mark(b))
assert mark(a) == "タイ" and mark(b) == "日本"
