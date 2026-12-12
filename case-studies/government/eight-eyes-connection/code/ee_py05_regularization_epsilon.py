"""ee_py05 正則化：計量に小さな値 ε を足す手当てと、ε で動く模様（第3章、第10章）

写像の向きの１つがつぶれる場所では、引き戻した計量 g = J^T J が退化する。
g に ε I を足すと計算はできるが、つぶれた場所の曲率は ε の選び方で大きく変わる。
ε を何通りか変えて、動く模様は手当ての副作用、動かない模様はデータの形と読む。
例：f(u, v) = (u, v^2)（v=0 で折れ返る写像）。g = diag(1, 4 v^2 + ε)。曲率 K = −(√G)'' / √G。
"""
import numpy as np

def K(v, eps, h=1e-4):
    s = lambda x: np.sqrt(4 * x**2 + eps)
    d2 = (s(v + h) - 2 * s(v) + s(v - h)) / h**2
    return -d2 / s(v)

rows = []
for eps in (1e-4, 1e-3, 1e-2):
    k0, k1 = K(0.0, eps), K(1.0, eps)
    rows.append((eps, k0, k1))
    print(f"ε = {eps:.0e}：つぶれた場所（v=0）の曲率 {k0:10.1f}、ふつうの場所（v=1）の曲率 {k1:8.4f}")
k0s = [r[1] for r in rows]; k1s = [r[2] for r in rows]
assert max(abs(x) for x in k0s) / min(abs(x) for x in k0s) > 10        # つぶれた場所の値は ε で大きく動く
assert max(abs(x) for x in k1s) < 0.01                                  # ふつうの場所の値はほぼ０のまま動かない
print("→ v=0 の大きな曲率は ε の副作用（動く模様）。v=1 の曲率はデータの形（動かない模様）")
