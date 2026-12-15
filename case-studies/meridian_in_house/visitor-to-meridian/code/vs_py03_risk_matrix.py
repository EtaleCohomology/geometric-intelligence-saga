# -*- coding: utf-8 -*-
"""第1章：リスクマトリックス（起こりやすさ×影響の大きさを１〜５の点数で区切る表）が、
量として違うリスクをどう扱うかを架空の例で示す。

コックス（2008年、Risk Analysis 28巻）の指摘のうち、次の２つを再現する。
  (1) 量として大きく違うリスクに、同じ評価を付ける（範囲の圧縮）
  (2) 量として小さいリスクに、大きいリスクより高い評価を付ける
数はすべて架空である。点数の区切り方を変えると、割合の数も変わる。
"""
import numpy as np

def score(x):
    """0〜1 の値を１〜５の点数に区切る（等間隔）。"""
    return int(min(5, 1 + np.floor(x * 5)))

def rating(p, s):
    return score(p) * score(s)          # 表の評価（点数の積）

def risk(p, s):
    return p * s                        # 量としてのリスク（期待損失）

# (1) 範囲の圧縮
a, b = (0.21, 0.21), (0.39, 0.39)
print("例(1)：評価", rating(*a), "と", rating(*b), "／量", round(risk(*a), 3), "と", round(risk(*b), 3))

# (2) 逆転
c, d = (0.41, 0.41), (0.79, 0.39)
print("例(2)：評価", rating(*c), "と", rating(*d), "／量", round(risk(*c), 3), "と", round(risk(*d), 3))

# でたらめに選んだ２つのリスクの組のうち、表が「正しく、はっきり」順位を付けられる割合
rng = np.random.default_rng(0)
N = 200_000
P = rng.random((N, 2)); S = rng.random((N, 2))
R = [rating(P[k, 0], S[k, 0]) for k in range(N)], [rating(P[k, 1], S[k, 1]) for k in range(N)]
R0, R1 = np.array(R[0]), np.array(R[1])
Q0, Q1 = P[:, 0] * S[:, 0], P[:, 1] * S[:, 1]
correct = ((R0 > R1) & (Q0 > Q1)) | ((R0 < R1) & (Q0 < Q1))
tie = R0 == R1
wrong = ((R0 > R1) & (Q0 < Q1)) | ((R0 < R1) & (Q0 > Q1))
print("正しく、はっきり順位が付く割合 =", round(correct.mean(), 3))
print("同じ評価になる割合 =", round(tie.mean(), 3), "／逆の順位になる割合 =", round(wrong.mean(), 3))

# 起こりやすさと影響の大きさが逆の向きに動くリスク（負の相関）では、どうなるか
p = rng.random(N); s = np.clip(1 - p + 0.05 * rng.standard_normal(N), 0, 1)
p2 = rng.random(N); s2 = np.clip(1 - p2 + 0.05 * rng.standard_normal(N), 0, 1)
r0 = np.array([rating(x, y) for x, y in zip(p, s)]); r1 = np.array([rating(x, y) for x, y in zip(p2, s2)])
q0, q1 = p * s, p2 * s2
corr = (((r0 > r1) & (q0 > q1)) | ((r0 < r1) & (q0 < q1))).mean()
wr = (((r0 > r1) & (q0 < q1)) | ((r0 < r1) & (q0 > q1))).mean()
print("負の相関のとき：正しい順位の割合 =", round(corr, 3), "、逆の順位の割合 =", round(wr, 3))

# 量としてのリスクが近いもの同士（期待損失が 0.10〜0.20 の帯に入るリスク）を比べる場合
def sample_band(n):
    out_p, out_s = [], []
    while len(out_p) < n:
        p = rng.random(n); s = rng.random(n); q = p * s
        keep = (q >= 0.10) & (q <= 0.20)
        out_p.extend(p[keep]); out_s.extend(s[keep])
    return np.array(out_p[:n]), np.array(out_s[:n])
bp, bs = sample_band(N); bp2, bs2 = sample_band(N)
b0 = np.array([rating(x, y) for x, y in zip(bp, bs)]); b1 = np.array([rating(x, y) for x, y in zip(bp2, bs2)])
g0, g1 = bp * bs, bp2 * bs2
bc = (((b0 > b1) & (g0 > g1)) | ((b0 < b1) & (g0 < g1))).mean()
bw = (((b0 > b1) & (g0 < g1)) | ((b0 < b1) & (g0 > g1))).mean()
print("量が近いリスク同士：正しい順位の割合 =", round(bc, 3), "、逆の順位の割合 =", round(bw, 3))
