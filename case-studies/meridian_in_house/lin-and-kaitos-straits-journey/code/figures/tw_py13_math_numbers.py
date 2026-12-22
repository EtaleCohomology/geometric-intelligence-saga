"""補助資料02（数学篇）の計算例の数を、すべて計算し直す。"""
import math

print('第1節　２つの帰り道')
pre, dur, act = 100, 80, 85
for r in [1, 0]:
    f = dur + r * (pre - dur)
    print(f'  回復の割合 r={r}: 見通し {f}, 実際との差 {f - act:+d}')
print(f'  実際の85から求めた r = {(act - dur) / (pre - dur)}')

print('第2節　来た道の印（mark 関数）')
def mark(seq, up=7, down=3, state=0):
    out = []
    for s in seq:
        if s > up:
            state = 1
        elif s < down:
            state = 0
        out.append(state)
    return out
print('  2,4,6,8,6,5 ->', mark([2, 4, 6, 8, 6, 5]))
print('  2,4,5       ->', mark([2, 4, 5]))
print('  8,6,4,2,4,5 ->', mark([8, 6, 4, 2, 4, 5], state=1))

print('第3節　レプリケーター方程式 dx/dt = x(1-x)(4x-2)')
g = lambda x: x * (1 - x) * (4 * x - 2)
dg = lambda x, h=1e-6: (g(x + h) - g(x - h)) / (2 * h)
for x in [0.4, 0.5, 0.6]:
    print(f'  x={x}: dx/dt = {g(x):+.3f}')
for x in [0, 0.5, 1]:
    print(f"  g'({x}) = {dg(x):+.2f}")
for x0 in [0.45, 0.55]:
    x, row = x0, [x0]
    for k in range(1, 501):
        x += 0.01 * g(x)
        if k % 100 == 0:
            row.append(round(x, 3))
    print(f'  {x0} から: 時間 0〜5 の値 {row}')

print('第5節　海面上昇の内訳')
print('  合計', 50 + 22 + 20 + 8, '%  速さの比', round(3.7 / 1.3, 2), ' 100年で', 3.7 * 100, 'mm')

print('第6節　横浜〜サンフランシスコ（地球を半径6371kmの球とする）')
R = 6371.0
la1, lo1 = math.radians(35.44), math.radians(139.64)
la2, lo2 = math.radians(37.77), math.radians(-122.42)
dlo = (lo2 - lo1 + math.pi) % (2 * math.pi) - math.pi
gc = 2 * R * math.asin(math.sqrt(math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2))
dpsi = math.log(math.tan(math.pi / 4 + la2 / 2) / math.tan(math.pi / 4 + la1 / 2))
q = (la2 - la1) / dpsi
rh = R * math.sqrt((la2 - la1) ** 2 + q * q * dlo * dlo)
print(f'  大円 {gc:.0f} km, 等角航路 {rh:.0f} km, 差 {rh - gc:.0f} km ({(rh - gc) / gc * 100:.1f}%)')

print('第7節　待つことの値打ち')
p = 0.5
print('  いますぐ決める 10, 待つ', -2 + p * 30 + (1 - p) * 10, ' 待つほうが得になる p の境目', 2 / 20)

print('第8節　戻らない日数')
def longest_run(series, th=1):
    run = best = 0
    for v in series:
        run = run + 1 if v >= th else 0
        best = max(best, run)
    return best
print('  取引先A', longest_run([0, 0, 9, 6, 4, 2, 1, 0, 0, 0]), '日, 取引先B', longest_run([0, 3, 3, 3, 3, 3, 3, 3, 3, 3]), '日')
