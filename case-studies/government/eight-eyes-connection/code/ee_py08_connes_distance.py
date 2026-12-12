"""ee_py08 コンヌの距離と、２枚の地図の隔たり（第10章）

点と点のあいだの「隔たりの長さ」の表しかない有限の点の集まりでも、
ディラック作用素 D（隣どうしの欄に、隔たりの長さの逆数を書いた表）を使って距離を定義できる。
d(p, q) = max { |f(p) − f(q)| : ||[D, f]|| ≤ 1 }。
"""
import itertools
import numpy as np
import cvxpy as cp

def Dmat(n, edges):
    D = np.zeros((n, n))
    for i, j, l in edges:
        D[i, j] = D[j, i] = 1.0 / l
    return D

def connes(D, p, q):
    n = len(D); f = cp.Variable(n)
    C = cp.multiply(D, np.ones((n, 1)) @ cp.reshape(f, (1, n), order='F') - cp.reshape(f, (n, 1), order='F') @ np.ones((1, n)))
    M = cp.bmat([[np.eye(n), C], [C.T, np.eye(n)]])
    cp.Problem(cp.Maximize(f[p] - f[q]), [(M + M.T) / 2 >> 0, cp.sum(f) == 0]).solve(solver="SCS", eps=1e-9, max_iters=200000)
    return f.value[p] - f.value[q]

d2 = connes(Dmat(2, [(0, 1, 3)]), 0, 1)
print(f"点が２つ、道の長さ３：コンヌの距離 {d2:.3f}")
assert abs(d2 - 3) < 1e-3
d3 = connes(Dmat(3, [(0, 1, 3), (1, 2, 4)]), 0, 2)
print(f"Ａ−Ｂが３、Ｂ−Ｃが４：ＡとＣのコンヌの距離 {d3:.3f}")
assert abs(d3 - 5) < 1e-3

# ２枚の地図の隔たり：同じ組どうしの距離の差の、いちばん大きい値（架空の表）
rng = np.random.default_rng(1028)
names = ["英国", "米国", "カナダ", "豪州", "NZ", "日本", "フランス", "ドイツ"]
calm = rng.integers(10, 40, size=(8, 8)); calm = np.triu(calm, 1); calm = calm + calm.T
crisis = calm.copy(); crisis[5, 6] = crisis[6, 5] = calm[5, 6] + 8; crisis[1, 7] = crisis[7, 1] = calm[1, 7] - 5
gap = np.abs(crisis - calm).max()
i, j = np.unravel_index(np.abs(crisis - calm).argmax(), calm.shape)
print(f"２枚の地図の隔たり：{gap}（いちばん大きいのは {names[i]} と {names[j]} の組）")
assert gap == 8
