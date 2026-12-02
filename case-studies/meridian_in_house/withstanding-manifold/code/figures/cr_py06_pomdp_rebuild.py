"""『持ちこたえる多様体』第6章：部分観測マルコフ決定過程で、仮の計算機を作り直す時期を決める。

数値は物語の仮のもの：作り直しに 20 時間、入り込まれたまま１日動かすと片づけに 100 時間、
作り直したばかりの計算機は、どの日にも 5％ の確率で入り込まれる。
物語では「もう１日使ったときに見込まれる片づけの時間」と「作り直しの 20 時間」を比べる（１日先だけを見る比べ方）。
このコードは、その比べ方を再現し、さらに先々まで見て最適化したときのしきい値も計算する。
"""
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()

p, REBUILD, CLEANUP = 0.05, 20.0, 100.0

# 1) 手がかりがないときの、入り込まれている確からしさ
belief = {d: 1 - (1 - p) ** d for d in range(1, 8)}
for d, b in belief.items():
    print(f"{d}日目：{b:.1%}　もう１日使ったときに見込まれる片づけの時間 {b * CLEANUP:.1f} 時間")
thr = REBUILD / CLEANUP
day = min(d for d, b in belief.items() if b > thr)
print(f"しきい値 {thr:.0%} を初めて超えるのは {day} 日目")
assert abs(belief[2] - 0.0975) < 1e-12 and day == 5

# 2) 怪しい手がかりが見つかったときの更新（ベイズの定理）。手がかりの出方は仮の値
p_sig_bad, p_sig_ok = 0.6, 0.1          # 入り込まれているとき 60％、いないとき 10％ の確率で手がかりが出る
b2 = belief[2]
post = b2 * p_sig_bad / (b2 * p_sig_bad + (1 - b2) * p_sig_ok)
print(f"２日目に怪しい手がかり：{b2:.1%} → {post:.1%}（しきい値を超えるので、２日目に作り直す）")
assert post > thr

# 3) 先々まで見る：作り直しから N 日ごとに作り直すときの、１日あたりの平均の費用
#    作り直した日は確からしさ０から始め、k 日目の確からしさは 1 − 0.95^(k−1)
def avg_cost(N):
    return (REBUILD + sum((1 - (1 - p) ** (k - 1)) * CLEANUP for k in range(1, N + 1))) / N


costs = {N: avg_cost(N) for N in range(1, 11)}
bestN = min(costs, key=costs.get)
print("作り直しの間隔ごとの、１日あたりの平均の費用:", {N: round(c, 2) for N, c in costs.items()})
print(f"先々まで見ると、{bestN} 日ごとに作り直すのが最も安い（そのときの最後の日の確からしさ "
      f"{1 - (1 - p) ** (bestN - 1):.1%}）")

# 割引のある価値反復で、確からしさのしきい値を求める（割引率 0.99）
bs = np.linspace(0, 1, 4001); V = np.zeros_like(bs); g = 0.99
for _ in range(20000):
    Vc = bs * CLEANUP + g * np.interp(bs + (1 - bs) * p, bs, V)
    Vr = REBUILD + g * np.interp(p, bs, V)
    Vn = np.minimum(Vc, Vr)
    if np.max(abs(Vn - V)) < 1e-10: break
    V = Vn
thr_full = bs[np.argmax(Vr <= Vc)]
print(f"価値反復（割引率 0.99）で求めたしきい値：約{thr_full:.1%}（１日先だけを見ると {thr:.0%}）")
assert thr_full < thr

fig, ax = plt.subplots(figsize=(7.5, 4))
d = np.arange(1, 8)
ax.plot(d, [belief[i] * 100 for i in d], "o-", color="#2b6cb0", label="入り込まれている確からしさ（手がかりなし）")
ax.axhline(thr * 100, color="#c53030", ls="--", label=f"１日先だけを見たしきい値 {thr:.0%}")
ax.axhline(thr_full * 100, color="#dd6b20", ls=":", label=f"先々まで見たしきい値 約{thr_full:.0%}")
ax.scatter([2], [post * 100], color="#805ad5", zorder=5, label="２日目に怪しい手がかり")
ax.set_xlabel("作り直してからの日数"); ax.set_ylabel("確からしさ（％）")
ax.set_title("作り直す時期は、確からしさのしきい値で決まる（仮の数値）", fontsize=10)
ax.legend(fontsize=8)
save(fig, "cr_py06_pomdp_rebuild.jpg")
