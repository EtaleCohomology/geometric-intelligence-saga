"""
yk_py03  網の目の上の層（胞体の層）と層のラプラシアン
本文：第5章「倉田教授と、２つの点」、第7章「新しい問い」

網の目の点 v に数の入れ物（茎）R^{d_v} を置き、辺 e=(u,v) に比べる場所 R^{d_e} を置く。
点から辺へ数を移す決まり（制限写像）F_{v,e}: R^{d_v} -> R^{d_e} を行列で与える。
辺 e の上の食い違い  (δx)_e = F_{v,e} x_v - F_{u,e} x_u
層のラプラシアン      L = δ^T δ
食い違いの大きさ      x^T L x = Σ_e ||(δx)_e||^2
（Hansen と Ghrist 2019 の定義。辺の向きの決め方で δ の符号は変わるが、L は変わらない）
"""
import numpy as np

class CellularSheaf:
    def __init__(self, node_dims):
        self.node_dims = dict(node_dims)
        self.nodes = list(self.node_dims)
        self.off = {}
        o = 0
        for v in self.nodes:
            self.off[v] = o; o += self.node_dims[v]
        self.N = o
        self.edges = []     # (u, v, F_u, F_v)

    def add_edge(self, u, v, Fu, Fv):
        Fu, Fv = np.atleast_2d(Fu).astype(float), np.atleast_2d(Fv).astype(float)
        assert Fu.shape[1] == self.node_dims[u] and Fv.shape[1] == self.node_dims[v]
        assert Fu.shape[0] == Fv.shape[0]
        self.edges.append((u, v, Fu, Fv))

    def coboundary(self):
        rows = []
        for u, v, Fu, Fv in self.edges:
            r = np.zeros((Fu.shape[0], self.N))
            r[:, self.off[u]:self.off[u] + self.node_dims[u]] = -Fu
            r[:, self.off[v]:self.off[v] + self.node_dims[v]] = Fv
            rows.append(r)
        return np.vstack(rows)

    def laplacian(self):
        d = self.coboundary(); return d.T @ d

    def stack(self, x):
        return np.concatenate([np.atleast_1d(x[v]).astype(float) for v in self.nodes])

    def edge_disagreements(self, x):
        out = []
        for u, v, Fu, Fv in self.edges:
            out.append(((u, v), Fv @ np.atleast_1d(x[v]) - Fu @ np.atleast_1d(x[u])))
        return out

# --- 本文の、いちばん小さな層（２つの点と１本の線） ---
S = CellularSheaf({"財務": 1, "リスク": 1})
S.add_edge("財務", "リスク", [[1.0]], [[1.5]])     # 財務は×1、リスクは×1.5
x = {"財務": 12.0, "リスク": 6.0}
L = S.laplacian()
X = S.stack(x)
print("L =\n", L)
(d,) = [dd for _, dd in S.edge_disagreements(x)]
print(f"線の上の値：財務 12, リスク {1.5*6:.0f}  食い違い {d[0]:+.0f}  大きさ {X @ L @ X:.0f}")
assert np.allclose(L, [[1, -1.5], [-1.5, 2.25]]) and abs(X @ L @ X - 9) < 1e-12

# 第7章：×1.5 を ×2 に変えると食い違いは 0
S2 = CellularSheaf({"財務": 1, "リスク": 1}); S2.add_edge("財務", "リスク", [[1.0]], [[2.0]])
X2 = S2.stack(x); e2 = X2 @ S2.laplacian() @ X2
print(f"×2 にしたときの大きさ {e2:.0f}")
assert abs(e2) < 1e-12

# --- 少し大きな網の目（ユキの第2階の例。数は説明のための仮の値） ---
# 財務の点の茎は２次元（売上への影響, 費用への影響）。ほかは１次元の点数。
R = CellularSheaf({"財務": 2, "規制": 1, "報復の規制": 1, "為替": 1, "供給網": 1})
to_profit = [[1.0, 1.0]]                       # 利益への影響 = 売上の減り + 費用の増え
R.add_edge("財務", "規制", to_profit, [[1.5]])
R.add_edge("財務", "報復の規制", to_profit, [[1.0]])
R.add_edge("財務", "為替", to_profit, [[2.0]])
R.add_edge("財務", "供給網", to_profit, [[0.8]])
R.add_edge("規制", "報復の規制", [[1.0]], [[1.0]])  # ２つの規制の点数は同じ物差し
x = {"財務": [7.0, 5.0], "規制": 6.0, "報復の規制": 9.0, "為替": 3.0, "供給網": 10.0}
for (u, v), dd in R.edge_disagreements(x):
    print(f"  {u}–{v}: 食い違い {dd[0]:+.2f}")
LR = R.laplacian(); XR = R.stack(x)
energy = XR @ LR @ XR
print(f"網の目全体の食い違いの大きさ {energy:.2f}")
manual = sum(float(dd @ dd) for _, dd in R.edge_disagreements(x))
assert abs(energy - manual) < 1e-9

# 層の拡散 x <- x - a L x は、食い違いが０の状態（L の零空間）へ近づく。
# 行き着く先は、もとの x を零空間へ直交射影したもの。
w, V = np.linalg.eigh(LR)
lam_min = w[w > 1e-9].min()
a = 2.0 / (w.max() + lam_min)                # 収束がいちばん速い歩幅
y = XR.copy(); steps = 0
while np.linalg.norm(LR @ y) > 1e-12 and steps < 10**6:
    y = y - a * (LR @ y); steps += 1
null = V[:, w < 1e-9]
proj = null @ (null.T @ XR)
print(f"零空間の次元 {null.shape[1]}、{steps} 歩の拡散のあとの食い違いの大きさ {y @ LR @ y:.2e}")
assert np.allclose(y, proj, atol=1e-6)
print("OK")
