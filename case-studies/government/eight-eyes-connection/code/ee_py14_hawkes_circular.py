"""ee_py14 ホークス過程と、円周の上の統計（第10章）

投稿の時刻の列を、外から来る出来事（本震）と、それが引き起こす出来事（余震）に分ける。
ホークス過程の強さ λ(t) = μ + Σ α β e^(−β (t − t_i))。引き継ぐ強さ α は１より小さくなければならない。
本震と余震の時刻を、１日を一周とする文字盤の上の矢印にして平均し、矢印の長さ R で「決まった時刻があるか」を見る。
簡単のため、余震がさらに余震を生む部分は省き、本震から１世代だけを作る。
数値はすべて架空のデータで、乱数の種を固定している。
"""
import numpy as np

rng = np.random.default_rng(1019)
T = 30.0                                     # 日
mu, alpha, beta = 2.0, 0.6, 6.0              # 外から来る率（１日あたり）、引き継ぐ強さ、減り方
assert alpha < 1

# 本震：１日の中の時刻に偏りがない（いくつもの時間帯から出ている）
n_main = rng.poisson(mu * T)
main = np.sort(rng.uniform(0, T, n_main))
# 余震：本震から少し遅れて出る。反応する人々の生活の時間帯（ヨーロッパの昼すぎ）に偏る
after = []
for t in main:
    k = rng.poisson(alpha)
    for _ in range(k):
        day = np.floor(t + rng.exponential(1 / beta))
        hour = (14 + rng.normal(0, 2.0)) % 24
        after.append(day + hour / 24)
after = np.sort(np.array(after))
print(f"本震 {len(main)} 件、余震 {len(after)} 件、余震の割合 {len(after)/(len(main)+len(after)):.2f}（目安 α/(1+α) = {alpha/(1+alpha):.2f}）")

def resultant(times):
    ang = 2 * np.pi * (times % 1.0)
    z = np.mean(np.exp(1j * ang))
    return abs(z), (np.angle(z) % (2 * np.pi)) / (2 * np.pi) * 24

def rayleigh_p(times):
    n = len(times); R, _ = resultant(times); Z = n * R**2
    return np.exp(-Z) * (1 + (2 * Z - Z**2) / (4 * n) - (24 * Z - 132 * Z**2 + 76 * Z**3 - 9 * Z**4) / (288 * n**2))

Rm, hm = resultant(main); Ra, ha = resultant(after)
print(f"本震：矢印の長さ R = {Rm:.2f}（レイリー検定 p = {rayleigh_p(main):.2f}）")
print(f"余震：矢印の長さ R = {Ra:.2f}、向き {ha:.1f} 時ごろ（レイリー検定 p = {rayleigh_p(after):.1e}）")
assert Rm < 0.2 and Ra > 0.6 and 12 <= ha <= 16
print("→ 本震には１日の決まった時刻がない。ただし、交代で出しているのか、機械が時刻を散らしているのかは、このデータでは見分けられない")
