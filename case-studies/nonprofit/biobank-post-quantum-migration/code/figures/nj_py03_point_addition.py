"""『二次元の影』第4章：５の時計の上の楕円曲線 y² = x³ + x + 1 の点の足し算。

点は (0,1)、(0,4)、(2,1)、(2,4)、(3,1)、(3,4)、(4,2)、(4,3) と無限に遠い点 O の９個。
(0, 1) を何回も足すと、９回目で O に戻り、９個の点をちょうど一回りする。
"""
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
p, a, b = 5, 1, 1
O = None


def add(P, Q):
    if P is O:
        return Q
    if Q is O:
        return P
    (x1, y1), (x2, y2) = P, Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return O
    if P == Q:
        lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return (x3, (lam * (x1 - x3) - y1) % p)


pts = [(x, y) for x in range(p) for y in range(p) if (y * y - x ** 3 - a * x - b) % p == 0]
assert pts == [(0, 1), (0, 4), (2, 1), (2, 4), (3, 1), (3, 4), (4, 2), (4, 3)]
# 足し算の規則（入れ替えてもよい、組み方を変えてもよい）を、すべての組で確認する
allp = pts + [O]
for P in allp:
    for Q in allp:
        assert add(P, Q) == add(Q, P)
        for R in allp:
            assert add(add(P, Q), R) == add(P, add(Q, R))
orbit, P = [], (0, 1)
for k in range(1, 10):
    orbit.append(P)
    P = add(P, (0, 1))
print("(0,1) の倍数：", orbit, "→ 次は", P)
assert orbit[:8] == [(0, 1), (4, 2), (2, 1), (3, 4), (3, 1), (2, 4), (4, 3), (0, 4)] and orbit[8] is O
# 折り返し：−(x, y) = (x, p − y)
assert add((0, 1), (0, 4)) is O

fig, ax = plt.subplots(figsize=(5.6, 5.0))
for x in range(p + 1):
    ax.axvline(x - 0.5, color="#ccc", lw=0.6)
    ax.axhline(x - 0.5, color="#ccc", lw=0.6)
xs, ys = zip(*pts)
ax.scatter(xs, ys, s=120, color="#2b7bb9", zorder=3)
for i in range(7):
    (x1, y1), (x2, y2) = orbit[i], orbit[i + 1]
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#d1782a", lw=1.3, shrinkA=8, shrinkB=8))
for i, (x, y) in enumerate(orbit[:8]):
    ax.text(x + 0.12, y + 0.18, f"{i + 1}", fontsize=10, color="#d1782a")
ax.set_xlim(-0.5, 4.5); ax.set_ylim(-0.5, 4.5)
ax.set_xticks(range(5)); ax.set_yticks(range(5))
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("(0, 1) を足していく：８個の点を回り、９回目で無限に遠い点へ", fontsize=10)
save(fig, "nj_py03_point_addition.jpg")
