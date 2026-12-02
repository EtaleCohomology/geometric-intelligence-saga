"""『持ちこたえる多様体』第7章：沈黙を、層の上の食い違いとして見つける。

別々の道で届く３つの件数（社内の記録、外部との接続、ログイン）を三角形の３つの点に置き、
各線に「いつもの比で掛け算した値と、実際の値のずれ」を置く。
整合性の半径（consistency radius）は、各線のずれのうち、いちばん大きいもの。
数値はすべて物語の中の架空の値である。
"""
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()

# いつもの比：社内の記録 = 外部との接続 × 2 = ログイン × 50、外部との接続 = ログイン × 25
NODES = ["社内の記録", "外部との接続", "ログイン"]
EDGES = [(0, 1, 2.0), (0, 2, 50.0), (1, 2, 25.0)]   # (点 a, 点 b, 比 r)：a ≒ r × b


def edge_gaps(x):
    """各線のずれ（相対）。b から見込まれる a の値 r×b と、実際の a の差を、r×b で割る"""
    gaps = []
    for a, b, r in EDGES:
        expected = r * x[b]
        gaps.append(abs(x[a] - expected) / expected if expected > 0 else 0.0)
    return np.array(gaps)


def consistency_radius(x):
    return edge_gaps(x).max()


def silent_nodes(x, thr=0.5):
    """ずれの大きい線がすべて集まる点を、黙っている点として指す"""
    bad = [i for i, g in enumerate(edge_gaps(x)) if g > thr]
    if not bad:
        return []
    cand = []
    for v in range(3):
        touching = [i for i, (a, b, _) in enumerate(EDGES) if v in (a, b)]
        if set(bad) == set(touching):
            cand.append(NODES[v])
    return cand


# 検算１：輪をひと回りした比の積が合っている（2 × 25 = 50）。
# 線の決まりをすべて満たす値の置き方（H⁰）は、定数倍を除いて１通りある
delta = np.array([[1, -2, 0], [1, 0, -50], [0, 1, -25]], float)   # 点の値 → 線のずれ（掛け算の決まり）
rank = np.linalg.matrix_rank(delta)
print(f"検算１：比の積 2×25 = {2*25}（= 50）、δ の階数 = {rank}、H⁰ の次元 = {3 - rank}")
assert 2 * 25 == 50 and rank == 2

# 検算２：ふだんの１分と、夜中の午前２時10分の１分
usual = np.array([3010, 1500, 60], float)
night = np.array([0, 1480, 58], float)
for name, x in [("ふだんの１分", usual), ("午前２時10分", night)]:
    g = edge_gaps(x)
    print(f"{name}：線のずれ 社内-外部 {g[0]:.2%}、社内-ログイン {g[1]:.2%}、外部-ログイン {g[2]:.2%}"
          f" → 整合性の半径 {consistency_radius(x):.2%}、黙っている点 {silent_nodes(x)}")
assert abs(consistency_radius(usual) - 10 / 3000) < 1e-9
assert consistency_radius(night) == 1.0
assert silent_nodes(night) == ["社内の記録"]
assert abs(edge_gaps(night)[2] - 30 / 1450) < 1e-9

# 検算３：点が２つで線が１本だと、どちらが黙っているかを指させない
pair_gap = abs(night[0] - 2 * night[1]) / (2 * night[1])
print(f"検算３：点が２つなら、ずれは {pair_gap:.0%}。社内の記録が０なのか、外部との接続が多すぎるのか、線１本では区別できない")

# 夜中の１時30分から３時30分までを、１分ごとに作る（架空のデータ）
rng = np.random.default_rng(14)
minutes = np.arange(90, 210)            # 午前０時からの分
act = rng.normal(1, 0.03, len(minutes))            # その１分の、社内全体の忙しさ（３つの数に共通）
F = (1500 * act * rng.normal(1, 0.005, len(minutes))).round()
L = (60 * act * rng.normal(1, 0.01, len(minutes))).round()
I = (3000 * act * rng.normal(1, 0.005, len(minutes))).round()
silent = (minutes >= 120) & (minutes < 160)
I[silent] = 0
I[minutes == 160] = 2 * 1500 * 41      # 40分ためていた記録が一度に届く
radius = np.array([consistency_radius(np.array([i, f, l])) for i, f, l in zip(I, F, L)])
print(f"沈黙の40分：整合性の半径の最小 {radius[silent].min():.0%}、ほかの時間（２時40分を除く）の最大 "
      f"{radius[~silent & (minutes != 160)].max():.2%}")
assert radius[silent].min() == 1.0 and radius[~silent & (minutes != 160)].max() < 0.1

fig, ax = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
lab = [f"{m // 60}:{m % 60:02d}" for m in minutes]
ax[0].plot(minutes, I, color="#2b6cb0", lw=1.4, label="社内の記録（中継の仕組みを通る）")
ax[0].plot(minutes, F * 2, color="#888", lw=1, ls="--", label="外部との接続 × 2（別の道）")
ax[0].set_ylim(0, 9000)
ax[0].set_ylabel("１分の件数")
ax[0].legend(loc="upper left", fontsize=8)
ax[0].set_title("SIEM が受け取った件数と、整合性の半径（架空のデータ）")
ax[1].plot(minutes, np.minimum(radius, 1.2), color="#c05621", lw=1.6)
ax[1].axvspan(120, 160, color="#d69e2e", alpha=0.25, label="「沈黙」と表示する時間")
ax[1].set_ylabel("整合性の半径")
ax[1].set_ylim(0, 1.25)
ax[1].legend(loc="upper left", fontsize=8)
ticks = minutes[::15]
ax[1].set_xticks(ticks, [f"{m // 60}:{m % 60:02d}" for m in ticks])
ax[1].set_xlabel("時刻")
save(fig, "cr_py01_silence_consistency_radius.jpg")
