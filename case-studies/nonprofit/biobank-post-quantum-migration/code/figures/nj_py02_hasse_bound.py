"""『二次元の影』第4章：楕円曲線 y² = x³ + x + 1 の点の数と、ハッセの定理。

点の数（無限に遠い点を含む）を N とすると、|N − (p + 1)| ≤ 2√p。
倉田教授が L 関数の材料として挙げた数 a_p = p + 1 − N も計算する。
（本文の「p から点の数を引いた数」は、無限に遠い点を除いた点の数で数えた値で、a_p と同じ。）
"""
import math
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
a, b = 1, 1


def count_points(p):
    sq = {}
    for y in range(p):
        sq[y * y % p] = sq.get(y * y % p, 0) + 1
    return 1 + sum(sq.get((x ** 3 + a * x + b) % p, 0) for x in range(p))  # 1 は無限に遠い点


def is_prime(n):
    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))


disc = -16 * (4 * a ** 3 + 27 * b ** 2)  # 判別式
bad = [p for p in range(2, 200) if is_prime(p) and disc % p == 0]
print("判別式", disc, "、悪い素数：", bad)
assert disc == -496 and bad == [2, 31]

table = {3: 4, 5: 9, 7: 5, 11: 14, 13: 18, 101: 105, 1009: 1034}
for p, N in table.items():
    assert count_points(p) == N, (p, count_points(p))
    print(f"p = {p:4d}：点 {N}（無限に遠い点を含む）、ずれ {N - (p + 1):+d}、2√p = {2 * math.sqrt(p):.1f}、a_p = {p + 1 - N}")
assert [p + 1 - table[p] for p in (3, 5, 7)] == [0, -3, 3]

ps = [p for p in range(2, 2000) if is_prime(p) and p not in bad]
dev = [count_points(p) - (p + 1) for p in ps]
assert all(abs(d) <= 2 * math.sqrt(p) for d, p in zip(dev, ps))
print(f"{len(ps)} 個の素数で、すべてハッセの範囲に入った")

fig, ax = plt.subplots(figsize=(7.6, 4.2))
ax.scatter(ps, dev, s=6, color="#2b7bb9", label="点の数 − (p + 1)")
xs = [x / 10 for x in range(10, 20000)]
ax.plot(xs, [2 * math.sqrt(x) for x in xs], color="#c0392b", lw=1, label="±2√p")
ax.plot(xs, [-2 * math.sqrt(x) for x in xs], color="#c0392b", lw=1)
ax.set_xlabel("素数 p")
ax.set_ylabel("p + 1 からのずれ")
ax.set_title("y² = x³ + x + 1：ずれは、いつも ±2√p の内側（ハッセの定理）")
ax.legend(fontsize=9)
save(fig, "nj_py02_hasse_bound.jpg")
