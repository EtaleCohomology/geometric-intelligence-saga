"""『二次元の影』第4章：フロベニウス写像の２つの数 α、β と、余りの世界のリーマン予想。

y² = x³ + x + 1 で、p の時計の点の数（無限に遠い点を含む）を N₁ とすると、
α + β = p + 1 − N₁、αβ = p。α と β は t² − (α + β)t + p = 0 の２つの解で、大きさはちょうど √p。
５の時計では t² + 3t + 5 = 0。さらに、目盛りを 25 個に広げた世界の点の数は
25 + 1 − (α² + β²) になるはずなので、実際に数えて確認する。
"""
import cmath, math
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()


def count(p):
    sq = {}
    for y in range(p):
        sq[y * y % p] = sq.get(y * y % p, 0) + 1
    return 1 + sum(sq.get((x ** 3 + x + 1) % p, 0) for x in range(p))


def alpha_beta(p):
    s = p + 1 - count(p)
    d = cmath.sqrt(s * s - 4 * p)
    return (s + d) / 2, (s - d) / 2


al, be = alpha_beta(5)
print("p = 5：α, β =", al, be, " |α| =", abs(al), " √5 =", math.sqrt(5))
assert abs(al + be + 3) < 1e-12 and abs(al * be - 5) < 1e-12 and abs(abs(al) - math.sqrt(5)) < 1e-12

# 25 個の目盛りの世界（５の時計に、２乗すると２になる数 r を付け足した世界）で、点を数える
p = 5
def mul(u, v):  # (a + b r)(c + d r)、r² = 2
    return ((u[0] * v[0] + 2 * u[1] * v[1]) % p, (u[0] * v[1] + u[1] * v[0]) % p)
F25 = [(a, b) for a in range(p) for b in range(p)]
sq = {}
for y in F25:
    k = mul(y, y); sq[k] = sq.get(k, 0) + 1
N2 = 1
for x in F25:
    x3 = mul(mul(x, x), x)
    rhs = ((x3[0] + x[0] + 1) % p, (x3[1] + x[1]) % p)
    N2 += sq.get(rhs, 0)
pred = 25 + 1 - (al ** 2 + be ** 2)
print("25 個の目盛りの世界の点の数：数えて", N2, "、α と β から", pred.real)
assert abs(N2 - pred) < 1e-9 and N2 == 27


def is_prime(n):
    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))


ps = [q for q in range(3, 3000) if is_prime(q) and q not in (2, 31)]
angles = []
for q in ps:
    a, b = alpha_beta(q)
    assert abs(abs(a) - math.sqrt(q)) < 1e-9 and abs(abs(b) - math.sqrt(q)) < 1e-9
    angles.append(cmath.phase(a))
print(f"{len(ps)} 個の素数で、|α| = |β| = √p を確認した")

fig, ax = plt.subplots(figsize=(5.2, 5.2))
t = [k / 200 * 2 * math.pi for k in range(201)]
ax.plot([math.cos(s) for s in t], [math.sin(s) for s in t], color="#999", lw=0.8)
ax.scatter([math.cos(s) for s in angles], [math.sin(s) for s in angles], s=5, color="#2b7bb9", label="α ÷ √p")
ax.scatter([math.cos(s) for s in angles], [-math.sin(s) for s in angles], s=5, color="#d1782a", label="β ÷ √p")
ax.set_aspect("equal"); ax.legend(fontsize=9, loc="lower right")
ax.set_title("α と β を √p で割ると、すべて半径１の円の上に乗る", fontsize=10)
save(fig, "nj_py07_frobenius.jpg")
