"""『二次元の影』第5章：11 で割った余りの世界の、次数２の同種写像。

y² = x³ + x の点 (x, y) を (y²/x², y(1 − x²)/x²) に写すと、行き先は y² = x³ + 7x の上に乗る。
(0, 0) と無限に遠い点 O は、行き先の O に写る（核）。12 個の点のすべての組で、足し算を保つ。
"""
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
p = 11
O = None


def make_add(a):
    def add(P, Q):
        if P is O:
            return Q
        if Q is O:
            return P
        (x1, y1), (x2, y2) = P, Q
        if x1 == x2 and (y1 + y2) % p == 0:
            return O
        lam = ((3 * x1 * x1 + a) * pow(2 * y1, -1, p) if P == Q else (y2 - y1) * pow(x2 - x1, -1, p)) % p
        x3 = (lam * lam - x1 - x2) % p
        return (x3, (lam * (x1 - x3) - y1) % p)
    return add


def points(a):
    return [(x, y) for x in range(p) for y in range(p) if (y * y - x ** 3 - a * x) % p == 0] + [O]


add1, add2 = make_add(1), make_add(7)
E1, E2 = points(1), points(7)


def phi(P):
    if P is O or P[0] == 0:
        return O
    x, y = P
    inv = pow(x * x, -1, p)
    return (y * y * inv % p, y * (1 - x * x) * inv % p)


assert len(E1) == 12
for P in E1:
    assert phi(P) in E2
kernel = [P for P in E1 if phi(P) is O]
assert kernel == [(0, 0), O]
for P in E1:
    for Q in E1:
        assert phi(add1(P, Q)) == add2(phi(P), phi(Q))
images = [phi(P) for P in E1]
print("y² = x³ + x の点（12 個）：", E1)
print("行き先：", images)
print("核：", kernel, "→ 次数２。行き先の曲線の点の数：", len(E2))
assert len(E2) == 12  # 同種写像でつながった曲線は、点の数が同じ

fig, ax = plt.subplots(figsize=(8.2, 4.4))
left = [P for P in E1]
right = E2
def lab(P): return "O" if P is O else f"({P[0]},{P[1]})"
for i, P in enumerate(left):
    ax.text(0, -i, lab(P), ha="right", va="center", fontsize=9,
            color="#c0392b" if P in kernel else "black")
for j, Q in enumerate(right):
    ax.text(1, -j, lab(Q), ha="left", va="center", fontsize=9)
for i, P in enumerate(left):
    j = right.index(phi(P))
    ax.plot([0.03, 0.97], [-i, -j], color="#c0392b" if P in kernel else "#2b7bb9", lw=0.9)
ax.text(0, 1, "y² = x³ + x", ha="right", fontsize=11)
ax.text(1, 1, "y² = x³ + 7x", ha="left", fontsize=11)
ax.set_xlim(-0.6, 1.6); ax.set_ylim(-12, 1.8); ax.axis("off")
ax.set_title("次数２の同種写像（11 の時計）：赤の２点が、行き先の無限に遠い点 O に写る", fontsize=10)
save(fig, "nj_py06_isogeny_mod11.jpg")
