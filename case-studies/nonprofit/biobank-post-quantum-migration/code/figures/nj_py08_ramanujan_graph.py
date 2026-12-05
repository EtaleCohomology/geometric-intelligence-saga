"""『二次元の影』第5章：超特異楕円曲線の、次数２の同種写像の地図（ラマヌジャン・グラフ）。

p = 431 の世界の超特異楕円曲線（町）を、次数２の道（モジュラー多項式 Φ₂ の根）でつなぐ。
- どの町からも、重複を数えて、ちょうど３本の道が出る
- いちばん大きい固有値は３。ほかの固有値の大きさは、どれも 2√2 ≈ 2.83 以下（ラマヌジャン・グラフ）
- 一歩ごとに、混ざっていない部分は最大でも 2√2 ÷ 3 ≈ 0.943 倍に縮む。１％以下になるまで約 78 歩
"""
import math
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
p = 431  # ４で割った余りが３なので、j = 1728 が超特異。F_{p²} = F_p[i]（i² = −1）で計算する
assert p % 4 == 3

A_ = np.arange(p, dtype=np.int64)
RE, IM = np.meshgrid(A_, A_, indexing="ij"); RE = RE.ravel(); IM = IM.ravel()  # F_{p²} の全要素


def m(a, b):  # (a0 + a1 i)(b0 + b1 i)
    return ((a[0] * b[0] - a[1] * b[1]) % p, (a[0] * b[1] + a[1] * b[0]) % p)


def c(n):
    return (n % p, 0)


def ad(*xs):
    return (sum(x[0] for x in xs) % p, sum(x[1] for x in xs) % p)


def coeffs(X):
    """Φ₂(X, Y) を Y の３次式とみたときの係数（Y³ の係数は１）。"""
    X2 = m(X, X); X3 = m(X2, X)
    c2 = ad(m(c(-1), X2), m(c(1488), X), c(-162000))
    c1 = ad(m(c(1488), X2), m(c(40773375), X), c(8748000000))
    c0 = ad(X3, m(c(-162000), X2), m(c(8748000000), X), c(-157464000000000))
    return c2, c1, c0


def vmul(a0, a1, b0, b1):
    return (a0 * b0 - a1 * b1) % p, (a0 * b1 + a1 * b0) % p


def roots(X):
    c2, c1, c0 = coeffs(X)
    Y2 = vmul(RE, IM, RE, IM); Y3 = vmul(*Y2, RE, IM)
    t2 = vmul(c2[0], c2[1], *Y2); t1 = vmul(c1[0], c1[1], RE, IM)
    v0 = (Y3[0] + t2[0] + t1[0] + c0[0]) % p; v1 = (Y3[1] + t2[1] + t1[1] + c0[1]) % p
    rs = [(int(RE[k]), int(IM[k])) for k in np.nonzero((v0 == 0) & (v1 == 0))[0]]
    # 重複度：導関数 3Y² + 2c2 Y + c1 も０なら２重、さらに 6Y + 2c2 も０なら３重
    out = []
    for r in rs:
        r2 = m(r, r)
        d1 = ad(m(c(3), r2), m(m(c(2), c2), r), c1)
        d2 = ad(m(c(6), r), m(c(2), c2))
        out += [r] * (1 + (d1 == (0, 0)) + (d1 == (0, 0) and d2 == (0, 0)))
    return out


start = (1728 % p, 0)
towns, queue, edges = [start], [start], {}
while queue:
    X = queue.pop()
    edges[X] = roots(X)
    assert len(edges[X]) == 3
    for Y in edges[X]:
        if Y not in towns:
            towns.append(Y); queue.append(Y)
n = len(towns)
print("町（超特異な j 不変量）の数：", n, "（目安 p/12 ≈", round(p / 12, 1), "）")
A = np.zeros((n, n))
for X, ys in edges.items():
    for Y in ys:
        A[towns.index(X), towns.index(Y)] += 1
ev = np.sort(np.linalg.eigvals(A).real)[::-1]
print("固有値：", np.round(ev, 3))
assert abs(ev[0] - 3) < 1e-9 and np.max(np.abs(ev[1:])) <= 2 * math.sqrt(2) + 1e-9
lam = np.max(np.abs(ev[1:]))
print(f"２番目に大きい固有値の大きさ {lam:.3f} ≤ 2√2 = {2 * math.sqrt(2):.3f}")
r = 2 * math.sqrt(2) / 3
steps = math.log(0.01) / math.log(r)
print(f"2√2 ÷ 3 = {r:.4f}。ずれが１％以下になる歩数：{steps:.1f} → 約 {math.ceil(steps)} 歩")
assert 78 <= steps <= 79

# でたらめに歩いたときの、町ごとの確率と、最後に落ち着く確率のずれ
# （j = 0 と j = 1728 の町は道の重なり方が特別なので、落ち着く確率は町ごとに少し違う）
P = A / 3
w, V = np.linalg.eig(P.T)
pi = np.real(V[:, np.argmin(np.abs(w - 1))]); pi = pi / pi.sum()
dist = np.zeros(n); dist[0] = 1
gaps = []
for k in range(80):
    gaps.append(0.5 * np.abs(dist - pi).sum())
    dist = dist @ P
assert gaps[-1] < 1e-3
fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.semilogy(range(80), gaps, "o-", ms=3, color="#2b7bb9", label=f"p = {p} の地図（町 {n} 個）")
ax.semilogy(range(80), [0.5 * r ** k for k in range(80)], "--", color="#c0392b", label="2√2 ÷ 3 ≈ 0.943 倍ずつ縮む線")
ax.axhline(0.01, color="#999", lw=0.8)
ax.set_xlabel("歩数"); ax.set_ylabel("落ち着く確率とのずれ")
ax.set_title("ラマヌジャン・グラフは、でたらめに歩くとすぐに混ざる")
ax.legend(fontsize=9)
save(fig, "nj_py08_ramanujan_graph.jpg")
