"""『二次元の影』第4章：円 x² + y² = 1 の、素数の時計の上の点の数。

２以外の素数 p で、p を４で割った余りが１なら p − 1 個、３なら p + 1 個。
理由は、傾き t の直線で円の点を一つずつ見つける方法で、1 + t² = 0 になる t
（２乗すると −１になる数）が時計の上にあるかどうかで決まる。
"""
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()


def circle_points(p):
    return [(x, y) for x in range(p) for y in range(p) if (x * x + y * y - 1) % p == 0]


def sqrt_minus_one(p):
    return [t for t in range(p) if (t * t + 1) % p == 0]


primes = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
for p in primes:
    n = len(circle_points(p))
    expected = p - 1 if p % 4 == 1 else p + 1
    assert n == expected
    # 傾きの方法：出発点 (−1, 0) に、使える傾きの数を足す
    by_slope = 1 + (p - len(sqrt_minus_one(p)))
    assert by_slope == n
    print(f"p = {p:2d}（４で割った余り {p % 4}）：点 {n:2d} 個、２乗して −１になる数 {sqrt_minus_one(p)}")

print("７の時計の点：", circle_points(7))
assert sorted(circle_points(7)) == sorted([(0, 1), (0, 6), (1, 0), (6, 0), (2, 2), (2, 5), (5, 2), (5, 5)])
# ２の時計では、x² + y² + 1 = (x + y + 1)²
for x in range(2):
    for y in range(2):
        assert (x * x + y * y + 1) % 2 == ((x + y + 1) ** 2) % 2
print("２の時計では、x² + y² + 1 と (x + y + 1)² がすべての点で一致する")

fig, ax = plt.subplots(figsize=(7.6, 4.2))
cols = ["#2b7bb9" if p % 4 == 1 else "#d1782a" for p in primes]
ax.bar([str(p) for p in primes], [len(circle_points(p)) for p in primes], color=cols)
ax.plot(range(len(primes)), primes, "k--", lw=1, label="p（目盛りの数）")
ax.bar([0], [0], color="#2b7bb9", label="４で割った余りが１：p − 1 個")
ax.bar([0], [0], color="#d1782a", label="４で割った余りが３：p + 1 個")
ax.set_xlabel("素数 p（時計の目盛りの数）")
ax.set_ylabel("円の上の点の数")
ax.set_title("円 x² + y² = 1 の点の数は、p を４で割った余りで決まる")
ax.legend(fontsize=9)
save(fig, "nj_py01_circle_points.jpg")
