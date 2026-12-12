"""ee_py01 接続とホロノミー：向きを輪に沿って運び、一周して戻らない輪を見つける（第9章）

８か国を点とする架空の網の目の上で、各国の「専門家の座標の向き」を角度で表す。
隣どうしの向きのずれ（接続）を線ごとに推定し、輪を一周したときのずれ（ホロノミー）を測る。
偽の情報が入った線があると、その線を通る輪だけが戻らない。
後半は、為替の輪（第9章のロカヤ・ティアウの問い）で、手数料を基準にして、増えて戻る輪だけに印を付ける。
数値はすべて架空のデータである。
"""
import itertools
import numpy as np
import networkx as nx

rng = np.random.default_rng(2039)
EDGES = [("英国", "日本"), ("英国", "米国"), ("日本", "米国"), ("日本", "ドイツ"), ("米国", "ドイツ"),
         ("日本", "フランス"), ("フランス", "ドイツ"), ("米国", "カナダ"), ("カナダ", "豪州"),
         ("豪州", "NZ"), ("NZ", "米国"), ("フランス", "米国")]
G = nx.Graph(EDGES)
nodes = sorted(G)

# 各国の本当の向き（度）。接続は「jの向き − iの向き」に小さな測定の揺れを足したもの
theta = {n: rng.uniform(-180, 180) for n in nodes}
def wrap(a):
    return (a + 180) % 360 - 180
conn = {}
for i, j in G.edges:
    conn[(i, j)] = wrap(theta[j] - theta[i] + rng.normal(0, 1.0))
    conn[(j, i)] = -conn[(i, j)]

# 偽の情報：日本と英国のあいだの線に、25度のずれを仕込む
FAKE = ("英国", "日本"); DELTA = 25.0
conn[FAKE] = wrap(conn[FAKE] + DELTA); conn[FAKE[::-1]] = -conn[FAKE]

def holonomy(cycle):
    return wrap(sum(conn[(cycle[k], cycle[(k + 1) % len(cycle)])] for k in range(len(cycle))))

loops = list(nx.simple_cycles(G, length_bound=4))
TOL = 5.0   # 測定の揺れから決めた許容の幅（度）
red = []
for c in loops:
    h = holonomy(c)
    flag = abs(h) > TOL
    print(f"{'戻らない' if flag else '戻る    '}  {' → '.join(c + [c[0]]):40s} ずれ {h:+6.1f} 度")
    if flag:
        red.append(c)

def edges_of(c):
    return {frozenset((c[k], c[(k + 1) % len(c)])) for k in range(len(c))}

print(f"\n調べた輪 {len(loops)} 個、戻らない輪 {len(red)} 個")
common = set.intersection(*[edges_of(c) for c in red])
print("戻らない輪がすべて通る線:", [tuple(e) for e in common])
# 戻らない輪をすべて説明でき、戻る輪には含まれない１本の線の候補
ok_edges = set().union(*[edges_of(c) for c in loops if c not in red])
cands = [tuple(e) for e in common if e not in ok_edges]
print("偽の情報が入った線の候補:", cands, f"→ {len(cands)} 通り")
assert len(red) == 3            # 本文：戻らない輪が３つ
assert len(cands) == 2          # 本文：候補の線は２本（日本と英国、英国と米国）

# ---- 後半：為替の輪 ----
print("\n為替の輪（１周の基準は、手数料の分だけ１より小さい）")
fee = 0.002                      # 両替１回の手数料（架空）
cur = ["EUR", "USD", "GBP", "JPY"]
rate = {("EUR", "USD"): 1.10, ("USD", "GBP"): 0.80, ("GBP", "EUR"): 1 / 0.88,
        ("USD", "JPY"): 150.0, ("JPY", "EUR"): 1 / 165.0, ("GBP", "JPY"): 190.0}   # GBP→JPY だけ、ある市場で相場より高い（架空）
for (a, b), r in list(rate.items()):
    rate[(b, a)] = 1 / r
def loop_return(c):
    v = 1.0
    for k in range(len(c)):
        v *= rate[(c[k], c[(k + 1) % len(c)])] * (1 - fee)
    return v
base = {3: (1 - fee) ** 3}
results = {}
for c in [["EUR", "USD", "GBP"], ["EUR", "USD", "JPY"], ["USD", "GBP", "JPY"]]:
    v = loop_return(c); results[tuple(c)] = v
    print(f"  {' → '.join(c + [c[0]])}: 戻り {v:.4f}  基準 {base[3]:.4f}  {'増えて戻る' if v > base[3] * 1.001 else ''}")
assert sum(v > base[3] * 1.001 for v in results.values()) == 1
