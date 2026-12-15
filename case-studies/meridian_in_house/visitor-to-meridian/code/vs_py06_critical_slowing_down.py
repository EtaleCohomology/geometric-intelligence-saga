# -*- coding: utf-8 -*-
"""第4章：臨界減速の３つの兆し（戻りの遅さ、揺れの大きさ、隣り合う時刻の相関）。

均衡のまわりの揺れをdx = −k x dt + σ dW（オルンシュタイン＝ウーレンベック過程）で表す。
k は均衡に戻る力。折れ目に近づくと k が小さくなる。
ケース１：k がゆっくり小さくなる（折れ目にゆっくり近づく）→ ３つの兆しが上がる
ケース２：k は変わらず、大きな揺れが一度に谷の外へ押し出す → 兆しは出ない
数はすべて架空である。兆しは証明ではなく、偽の警報も、出ない場合もある。
"""
import numpy as np

def simulate(k_path, sigma, rng, shock_at=None, shock=0.0):
    x = np.zeros(len(k_path))
    for t in range(1, len(k_path)):
        x[t] = x[t-1] - k_path[t] * x[t-1] + sigma * rng.standard_normal()
        if shock_at is not None and t == shock_at:
            x[t] += shock
    return x

def indicators(x, window=200):
    var, ac1 = [], []
    for t in range(window, len(x) + 1, window):
        w = x[t-window:t] - x[t-window:t].mean()
        var.append(w.var())
        ac1.append(np.corrcoef(w[:-1], w[1:])[0, 1])
    ac1 = np.array(ac1)
    recovery_time = -1 / np.log(np.clip(ac1, 1e-6, 0.9999))   # 戻りの遅さ（相関から推定した時定数）
    return np.array(var), ac1, recovery_time

def kendall_tau(y):
    n = len(y); s = 0
    for i in range(n):
        for j in range(i+1, n):
            s += np.sign(y[j] - y[i])
    return s / (n * (n - 1) / 2)

rng = np.random.default_rng(7)
T = 2000
k_slow = np.linspace(0.5, 0.02, T)              # ケース１：戻る力が少しずつ弱まる
x1 = simulate(k_slow, 0.1, rng)
v1, a1, rt1 = indicators(x1)
print("ケース１（ゆっくり折れ目に近づく）")
print("  揺れの大きさ（分散）:", np.round(v1, 4))
print("  隣り合う時刻の相関  :", np.round(a1, 3))
print("  戻りの遅さ（時定数）:", np.round(rt1, 2))
print("  上がり方（ケンドールの順位相関）：分散", round(kendall_tau(v1), 2),
      "、相関", round(kendall_tau(a1), 2), "、戻りの遅さ", round(kendall_tau(rt1), 2))

k_fixed = np.full(T, 0.5)                       # ケース２：戻る力は変わらない
x2 = simulate(k_fixed, 0.1, rng, shock_at=1900, shock=3.0)
v2, a2, rt2 = indicators(x2[:1900])             # 押し出される直前までの兆し
print("ケース２（大きな揺れが一度に押し出す）")
print("  押し出される前の上がり方：分散", round(kendall_tau(v2), 2),
      "、相関", round(kendall_tau(a2), 2), "（兆しは出ない）")
