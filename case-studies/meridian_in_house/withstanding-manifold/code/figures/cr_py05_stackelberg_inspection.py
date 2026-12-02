"""『持ちこたえる多様体』第6章：シュタッケルベルク・ゲームで、点検の予定の混ぜ方を決める。

守る側は、抽象的な４つの点検の対象 A〜D に、１日１回の点検をどの確率で配るか（混合戦略）を先に決める。
攻める側は、その確率を観察してから、自分にいちばん得な対象を１つ選ぶ。
守る側の得が最大になる確率の配分を、線形計画法（一次式の制約のもとで一次式を最大にする計算）で求める。
対象と利得はすべて架空。攻撃の手口や、おとりの中身は扱わない。
"""
import numpy as np
from scipy.optimize import linprog
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()

T = ["対象A", "対象B", "対象C", "対象D"]
# 攻める側：点検されていない対象を選ぶと得 Ua_u、点検されている対象を選ぶと得 Ua_c
Ua_u = np.array([10, 6, 4, 2], float); Ua_c = np.array([-5, -4, -3, -1], float)
# 守る側：点検されている対象が選ばれると Ud_c、点検されていない対象が選ばれると Ud_u
Ud_c = np.array([5, 3, 2, 1], float); Ud_u = np.array([-10, -6, -4, -2], float)
m = 1.0                                       # １日に点検できる回数


def solve(t):
    """攻める側が対象 t を選ぶ（いちばん得になる）という条件のもとで、守る側の得を最大にする"""
    n = len(T)
    c = np.zeros(n); c[t] = -(Ud_c[t] - Ud_u[t])                 # 守る側の得 = Ud_u[t] + c_t (Ud_c - Ud_u)
    A, b = [], []
    for s in range(n):                                            # 攻める側の得：t ≥ s
        if s == t: continue
        row = np.zeros(n)
        row[s] += (Ua_c[s] - Ua_u[s]); row[t] -= (Ua_c[t] - Ua_u[t])
        A.append(row); b.append(Ua_u[t] - Ua_u[s])
    A.append(np.ones(n)); b.append(m)
    r = linprog(c, A_ub=A, b_ub=b, bounds=[(0, 1)] * n)
    if not r.success: return None, -np.inf
    return r.x, Ud_u[t] - r.fun


best = max((solve(t) + (t,) for t in range(len(T))), key=lambda z: z[1])
cov, val, tgt = best
att = Ua_u + cov * (Ua_c - Ua_u)
print("点検の確率の配分:", {k: round(float(v), 3) for k, v in zip(T, cov)})
print("攻める側の得（各対象）:", np.round(att, 3), "→ 選ぶ対象", T[tgt])
print(f"守る側の得：{val:.3f}")

# 比べる：ただの乱数（どの対象も同じ確率 1/4）
uni = np.full(len(T), m / len(T))
att_u = Ua_u + uni * (Ua_c - Ua_u); t_u = int(np.argmax(att_u))
val_u = Ud_u[t_u] + uni[t_u] * (Ud_c[t_u] - Ud_u[t_u])
print(f"ただの乱数（各 1/4）：攻める側は {T[t_u]} を選び、守る側の得は {val_u:.3f}")
assert abs(cov.sum() - m) < 1e-6 and val > val_u

# 毎日の点検の対象は、決めた確率でさいころを振って選ぶ（14 日分）
rng = np.random.default_rng(2038)
days = rng.choice(len(T), size=14, p=cov / cov.sum())
print("14 日分の点検の対象:", [T[d] for d in days])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
x = np.arange(len(T))
ax[0].bar(x - 0.2, cov, 0.4, color="#2b6cb0", label="ゲーム理論で決めた確率")
ax[0].bar(x + 0.2, uni, 0.4, color="#a0aec0", label="ただの乱数（同じ確率）")
ax[0].set_xticks(x, T); ax[0].set_ylabel("点検する確率"); ax[0].legend(fontsize=8)
ax[0].set_title("点検の確率の配分（架空の値）", fontsize=10)
ax[1].bar(["ゲーム理論", "ただの乱数"], [val, val_u], color=["#2b6cb0", "#a0aec0"])
ax[1].axhline(0, color="#444", lw=0.8)
ax[1].set_ylabel("守る側の得（架空の単位）")
ax[1].set_title("攻める側が最善の対象を選んだときの、守る側の得", fontsize=10)
save(fig, "cr_py05_stackelberg_inspection.jpg")
