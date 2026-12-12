"""ee_py04 普遍係数定理：係数を変えると穴の数が変わる（第3章、第10章）

点が６つ、辺が15本、三角形が10枚の、いちばん小さな実射影平面で、
係数を２、３、５と変えて穴の数（ベッチ数）を計算する。係数２のときだけ、１次と２次の穴が１つずつ見える。
"""
import itertools
import numpy as np

F = [(1, 2, 4), (1, 2, 6), (1, 3, 5), (1, 3, 6), (1, 4, 5), (2, 3, 4), (2, 3, 5), (2, 5, 6), (3, 4, 6), (4, 5, 6)]
E = sorted({tuple(sorted(e)) for f in F for e in itertools.combinations(f, 2)})
assert (6, len(E), len(F)) == (6, 15, 10)

def rank_mod(M, p):
    M = M.copy() % p; r = 0
    for col in range(M.shape[1]):
        piv = next((i for i in range(r, M.shape[0]) if M[i, col] % p), None)
        if piv is None:
            continue
        M[[r, piv]] = M[[piv, r]]; M[r] = (M[r] * pow(int(M[r, col]), -1, p)) % p
        for i in range(M.shape[0]):
            if i != r and M[i, col]:
                M[i] = (M[i] - M[i, col] * M[r]) % p
        r += 1
    return r

idx = {e: i for i, e in enumerate(E)}
d1 = np.zeros((6, len(E)), int)
for k, (a, b) in enumerate(E):
    d1[a - 1, k] = -1; d1[b - 1, k] = 1
d2 = np.zeros((len(E), len(F)), int)
for k, (a, b, c) in enumerate(F):
    d2[idx[(b, c)], k] = 1; d2[idx[(a, c)], k] = -1; d2[idx[(a, b)], k] = 1
assert not (d1 @ d2).any()            # へりのへりは０

res = {}
for p in (2, 3, 5):
    r1, r2 = rank_mod(d1, p), rank_mod(d2, p)
    res[p] = (6 - r1, len(E) - r1 - r2, len(F) - r2)
    print(f"係数 {p}：０次 {res[p][0]}、１次 {res[p][1]}、２次 {res[p][2]}")
assert res[2] == (1, 1, 1) and res[3] == (1, 0, 0) and res[5] == (1, 0, 0)
print("係数２でだけ見える穴は、整数の係数の１次のホモロジーにある『ねじれ』Z/2 による")
