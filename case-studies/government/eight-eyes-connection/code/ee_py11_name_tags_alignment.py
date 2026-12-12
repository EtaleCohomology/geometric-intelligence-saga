"""ee_py11 名札をそろえてから比べる（第8章、第9章、第13章）

国ごとに学習した地図では、軸の並び順と向き（名札）がばらばらになりうる。
並べ替えと符号を合わせてから比べ、合わせても残る差だけを本当の違いとして報告する。
後半：向きのずれた８本の矢印をそのまま平均すると縮む。そろえてから平均すると、もとの長さに戻る（第13章）。
"""
import itertools
import numpy as np

rng = np.random.default_rng(15)
n, d = 200, 4
Z = rng.normal(size=(n, d))
perm, sign = [2, 0, 3, 1], np.array([1, -1, 1, -1])
Zb = (Z[:, perm] * sign) + 0.05 * rng.normal(size=(n, d))
Zb[:50, 2] += 0.8                            # 合わせても残る、本当の違い（ある国の地図の一部）

def align(A, B):
    best = None
    for p in itertools.permutations(range(d)):
        Bp = B[:, p]; s = np.sign(np.sum(A * Bp, axis=0)); s[s == 0] = 1
        err = np.linalg.norm(A - Bp * s)
        if best is None or err < best[0]: best = (err, p, s)
    return best

raw = np.linalg.norm(Z - Zb)
err, p, s = align(Z, Zb)
print(f"そのまま比べた差 {raw:.1f}、名札をそろえたあとの差 {err:.1f}、見つけた並び {p}、符号 {s}")
resid = np.abs(Z - Zb[:, p] * s).mean(axis=0)
print("そろえても残る差（軸ごと）：", resid.round(3))
assert err < raw / 3
assert resid.max() > 3 * np.median(resid)

# 第13章：長さ 0.8 の矢印、向きのずれ（度）
ang = np.deg2rad([0, 10, -10, 55, -50, 60, -55, 5])
naive = 0.8 * np.mean(np.cos(ang))
aligned = 0.8 * np.mean(np.cos(ang - ang))
print(f"８本の矢印：そのまま平均 {naive:.2f}、そろえてから平均 {aligned:.2f}")
assert round(naive, 2) == 0.63 and round(aligned, 2) == 0.80
