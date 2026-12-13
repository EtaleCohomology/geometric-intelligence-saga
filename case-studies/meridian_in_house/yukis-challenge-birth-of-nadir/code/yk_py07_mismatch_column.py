"""
yk_py07  CFO と CRO の表のあいだに足す「新しい欄」と、色の決まり
本文：第6章「金曜日の夕方の休憩室」「２つの答え」「読み合わせ」

毎朝、財務の部門の数 p_t（利益への影響, 億円）と、リスクの部門の点数 s_t を受け取り、
yk_py03 と同じ２つの点の層（制限写像 ×1 と ×1.5）で食い違いの大きさ
  E_t = (1.5 s_t - p_t)^2
を計算する。模擬データでは、
  ・ふだんは小さな揺れ
  ・ときどき１日だけの大きな揺れ（すぐ戻る）
  ・120 日目から、２つの部門の見方が本当に分かれ始める
とした。２つの色の決まりを比べる。
  決まり１：E_t がしきい値を超えた日に色をつける
  決まり２：E_t がしきい値を３日続けて超えたまま戻らないときに色をつける
    （ジュリアンの「食い違いの大きさより、戻らない日数を見る」）
色がついた日に、先週から自分の数が大きく動いたほうの部門を「最初に電話をかける側」とする。
しきい値と日数は、人が決めて書き残す数である。
"""
import numpy as np
rng = np.random.default_rng(5)
D, SHIFT = 200, 120
p = 12.0 + rng.normal(0, 0.8, D)                         # 財務の見通し
s = 8.0 + rng.normal(0, 0.4, D)                          # リスクの点数（1.5 倍で 12 億円）
spikes = rng.choice(np.arange(5, SHIFT - 5), size=8, replace=False)
s[spikes] += rng.choice([-1, 1], size=8) * 3.0           # 1日だけの大きな揺れ
s[SHIFT:] += np.linspace(0.5, 3.0, D - SHIFT)            # リスクの見方が分かれ始める

E = (1.5 * s - p) ** 2
THRESH, DAYS = 9.0, 3                                    # 人が決める数（食い違い 3 億円に相当）
rule1 = E > THRESH
run = np.zeros(D, dtype=int)
for t in range(D):
    run[t] = (run[t - 1] + 1 if t > 0 else 1) if rule1[t] else 0
rule2 = run >= DAYS

def summary(flag, name):
    false = int(flag[:SHIFT].sum())
    first = np.argmax(flag[SHIFT:]) + SHIFT if flag[SHIFT:].any() else None
    print(f"{name}: 分かれ始める前の色 {false} 日, 分かれ始めてから最初の色 {first - SHIFT if first is not None else '―'} 日後")
    return false, first
f1, d1 = summary(rule1, "決まり１（超えた日）     ")
f2, d2 = summary(rule2, "決まり２（３日続けて戻らない）")
assert f2 < f1 and f2 == 0
assert d2 is not None and d2 - SHIFT <= 60

# 最初に電話をかける側
t = d2
dp = abs(p[t] - p[t - 5]); ds = abs(1.5 * s[t] - 1.5 * s[t - 5])
side = "CRO の部門（リスクの見方が動いた）" if ds > dp else "CFO の部門（財務の見通しが動いた）"
print(f"{t} 日目：先週からの動き 財務 {dp:.2f} 億円, リスク {ds:.2f} 億円 → 最初に電話をかけるのは {side}")
assert ds > dp            # 模擬データでは、動いたのはリスクの見方
print("OK")
