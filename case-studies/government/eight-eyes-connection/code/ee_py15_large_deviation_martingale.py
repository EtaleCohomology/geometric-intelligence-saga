"""ee_py15 大偏差の見積もりと、検定のマルチンゲール（第15章）

40か国のうち、ある四半期に12か国以上（30％以上）が移る確率を、二項分布で正確に計算し、
チェルノフの上界 exp(−n KL(0.3 || 0.1)) と比べる。共通の衝撃がある場合の確率も見る。
後半：検定のマルチンゲール。移った国に掛け率３、移らなかった国に 7/9 を掛ける。
本当の割合が10％のままなら、１回の掛け率の平均はちょうど１になる。
"""
import math
from scipy.stats import binom

kl = lambda a, p: a * math.log(a / p) + (1 - a) * math.log((1 - a) / (1 - p))
exact = binom.sf(11, 40, 0.1)
chern = math.exp(-40 * kl(0.3, 0.1))
print(f"40か国のうち12か国以上が移る確率：正確な値 {exact:.5f}、チェルノフの上界 {chern:.4f}（{chern/exact:.1f} 倍）")
assert round(exact, 5) == 0.00038 and round(chern, 4) == 0.0021 and round(chern / exact, 1) == 5.6

# 共通の衝撃：10％の確率で、移る確率が 30％の四半期がある（平均は 10％のまま）
p_low = (0.1 - 0.1 * 0.3) / 0.9
mix = 0.1 * binom.sf(11, 40, 0.3) + 0.9 * binom.sf(11, 40, p_low)
print(f"共通の衝撃がある場合：12か国以上が移る確率 {mix:.3f}")
assert round(mix, 3) == 0.056

# 検定のマルチンゲール
up, down = 3.0, 7 / 9
for p in (0.10, 0.05, 0.12):
    m = p * up + (1 - p) * down
    print(f"本当の割合 {p:.0%}：１回の掛け率の平均 {m:.3f}")
assert abs(0.1 * up + 0.9 * down - 1) < 1e-12 and round(0.05 * up + 0.95 * down, 2) == 0.89
# 複数の地域を同時に見るとき：全体を５％に保ついちばん簡単な方法（ボンフェローニ）
print(f"12の地域を見るとき、各地域のしきい値は 20 ではなく 12 ÷ 0.05 = {12/0.05:.0f}")
assert 12 / 0.05 == 240
