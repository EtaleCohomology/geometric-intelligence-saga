"""ee_py09 共有の網の目の細いところ：線の曲率、２番目の固有値、チーガーの不等式（第11章）

架空の網の目：Five Eyes の５か国はすべて互いに結ばれ、日仏独の３か国も互いに結ばれる。
２つの集まりのあいだの線は、日本−米国、フランス−英国、ドイツ−米国の３本（合わせて16本）。
正規化したラプラシアンの２番目の固有値 λ2 と、チーガーの定数 h は、λ2/2 ≤ h ≤ √(2 λ2) を満たす。
λ2 は細さそのものではなく、細さを両側から挟む幅を与える（第11章のウォーカーの指摘）。
"""
import itertools
import numpy as np
import networkx as nx
import ot

FE = ["英国", "米国", "カナダ", "豪州", "NZ"]; T3 = ["日本", "フランス", "ドイツ"]
def base():
    G = nx.Graph(); G.add_edges_from(itertools.combinations(FE, 2)); G.add_edges_from(itertools.combinations(T3, 2))
    G.add_edges_from([("日本", "米国"), ("フランス", "英国"), ("ドイツ", "米国")]); return G

def forman(G, u, v):            # 三角形を含めたフォルマン曲率（重みのない網の目）
    return 4 - G.degree(u) - G.degree(v) + 3 * len(set(G[u]) & set(G[v]))

def ollivier(G, u, v, alpha=0.0):
    D = dict(nx.all_pairs_shortest_path_length(G))
    def m(x):
        d = {x: alpha}
        for y in G[x]: d[y] = d.get(y, 0) + (1 - alpha) / G.degree(x)
        return d
    mu, mv = m(u), m(v); A, B = list(mu), list(mv)
    M = np.array([[D[a][b] for b in B] for a in A], float)
    return 1 - ot.emd2(np.array([mu[a] for a in A]), np.array([mv[b] for b in B]), M)

def lam2(G):
    L = nx.normalized_laplacian_matrix(G, nodelist=sorted(G)).toarray()
    return np.linalg.eigvalsh(L)[1]

def cond(G, S):
    S = set(S); cut = sum((u in S) != (v in S) for u, v in G.edges)
    vs = sum(G.degree(x) for x in S); vt = sum(G.degree(x) for x in G if x not in S)
    return cut / min(vs, vt)

def cheeger(G):
    n = list(G)
    return min((cond(G, S), S) for k in range(1, len(n) // 2 + 1) for S in itertools.combinations(n, k))

G = base()
assert G.number_of_edges() == 16
fm = {(u, v): forman(G, u, v) for u, v in G.edges}
neg = {e: k for e, k in fm.items() if k < 0}
print("フォルマン曲率が負の線：", neg)
assert sorted(neg.values()) == [-4, -2, -2]
o = ollivier(G, "英国", "フランス")
print(f"英国−フランスのオリヴィエの曲率（α=0）：{o:.3f}")
assert abs(o - (-0.27)) < 0.01
print(f"米国−日本、米国−ドイツのオリヴィエの曲率：{ollivier(G,'米国','日本'):.3f}、{ollivier(G,'米国','ドイツ'):.3f}")

l2 = lam2(G); h, S = cheeger(G)
print(f"λ2 = {l2:.3f}、チーガーの不等式の幅 {l2/2:.3f} ≤ h ≤ {np.sqrt(2*l2):.3f}、実際に切った細さ h = {h:.3f}（{S}）")
assert round(l2, 3) == 0.371 and round(l2 / 2, 3) == 0.186 and round(np.sqrt(2 * l2), 3) == 0.861
assert abs(h - 1 / 3) < 1e-12

# 外側の線を２本足したとき（第11章の後半）
G2 = base(); G2.add_edges_from([("英国", "ドイツ"), ("米国", "フランス")])
l2b, (h2, S2) = lam2(G2), cheeger(G2)
print(f"線を足したあと：λ2 = {l2b:.3f}、Five Eyes と３か国の境目の細さ {cond(G2, FE):.3f}、いちばん細い切り方 {h2:.3f}")
assert round(l2b, 3) == 0.463 and round(cond(G2, FE), 3) == 0.455 and abs(h2 - 1 / 3) < 1e-12
