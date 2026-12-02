"""『持ちこたえる多様体』第7章：カプラン・マイヤー法で、記録の流れが戻るまでの時間を推し量る。

12 回の小さな障害（練習のための仮の数字）。15 分の１回と 30 分の１回は、観測の途中で打ち切られた。
信頼区間は、グリーンウッドの式と、対数の対数をとる方法（log−log 変換）で計算する。
"""
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()

t = np.array([3, 5, 5, 8, 10, 12, 15, 15, 20, 25, 30, 60], float)
event = np.array([1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1])   # 0 は打ち切り（その時間まで、まだ止まっていた）

S, gw = 1.0, 0.0
rows = []
for u in np.unique(t[event == 1]):
    n_risk = int((t >= u).sum()); d = int(((t == u) & (event == 1)).sum())
    S *= 1 - d / n_risk
    if n_risk > d:
        gw += d / (n_risk * (n_risk - d))
    rows.append((u, n_risk, d, S, gw))
    print(f"{u:4.0f} 分：まだ止まっていた {n_risk:2d} 回、戻った {d} 回 → まだ止まっている割合 {S:.1%}")


def S_at(x):
    s = 1.0; g = 0.0
    for u, n_risk, d, Su, gwu in rows:
        if u <= x: s, g = Su, gwu
    return s, g


s40, g40 = S_at(40)
z = 1.959964
se = np.sqrt(g40) / abs(np.log(s40))
lo, hi = s40 ** np.exp(z * se), s40 ** np.exp(-z * se)
median = min(r[0] for r in rows if r[3] <= 0.5)
print(f"中央値（半分が戻る時間）：{median:.0f} 分")
print(f"40 分を過ぎても止まっている割合：{s40:.1%}（95％信頼区間 {lo:.1%}〜{hi:.1%}）")
assert abs(rows[0][3] - 11 / 12) < 1e-12 and abs(rows[1][3] - 0.75) < 1e-12
assert median == 12 and round(s40, 3) == 0.208 and round(lo, 3) == 0.035 and round(hi, 3) == 0.479

# 図：階段の形の推定と、信頼区間
xs = np.linspace(0, 65, 651)
Sv, Lv, Hv = [], [], []
for x in xs:
    s, g = S_at(x)
    Sv.append(s)
    if 0 < s < 1 and g > 0:
        e = np.sqrt(g) / abs(np.log(s)); Lv.append(s ** np.exp(z * e)); Hv.append(s ** np.exp(-z * e))
    else:
        Lv.append(np.nan); Hv.append(np.nan)
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.step(xs, np.array(Sv) * 100, where="post", color="#2b6cb0", label="まだ止まっている割合（推定）")
ax.fill_between(xs, np.array(Lv) * 100, np.array(Hv) * 100, step="post", color="#90cdf4", alpha=0.4, label="95％信頼区間")
cens = t[event == 0]
ax.plot(cens, [S_at(c)[0] * 100 for c in cens], "|", color="#1a202c", ms=12, mew=2, label="観測の打ち切り")
ax.axvline(40, color="#c53030", ls="--", lw=1)
ax.text(41, 55, f"40 分：{s40:.1%}\n（{lo:.1%}〜{hi:.1%}）", color="#c53030", fontsize=9)
ax.set_xlabel("障害が始まってからの時間（分）"); ax.set_ylabel("まだ止まっている割合（％）")
ax.set_title("12 回の仮の障害から推し量った、戻るまでの時間", fontsize=10)
ax.legend(fontsize=8.5)
save(fig, "cr_py08_kaplan_meier.jpg")
