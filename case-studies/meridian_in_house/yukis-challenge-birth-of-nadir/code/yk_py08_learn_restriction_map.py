"""
yk_py08  制限写像の中の数（×1.5）を、人が決めるか、過去の事例から学ぶか
本文：第5章「倉田教授と、２つの点」、第7章「新しい問い」

写像の形（１次元から１次元への掛け算１つ）は人が決める。
中の数 c を、過去の規制の事例（リスクの点数 s_i, 実際の利益への影響 y_i）から
原点を通る最小二乗で学ぶ：  c_hat = Σ s_i y_i / Σ s_i^2
人が決めた数 c_human = 1.5 と比べ、「事例がいくつあれば、学んだ数のほうが当たるか」を
後ろ向きの検証（一つ抜きの交差検証）で確認する。
模擬データの真の数は 1.7、ノイズの大きさは事例ごとに 3 億円とする（どちらも仮の値）。
"""
import numpy as np
rng = np.random.default_rng(2)
C_TRUE, C_HUMAN, NOISE = 1.7, 1.5, 3.0

def loo_errors(s, y):
    e_learn, e_human = [], []
    for i in range(len(s)):
        m = np.ones(len(s), bool); m[i] = False
        c_hat = (s[m] @ y[m]) / (s[m] @ s[m])
        e_learn.append((c_hat * s[i] - y[i]) ** 2)
        e_human.append((C_HUMAN * s[i] - y[i]) ** 2)
    return np.mean(e_learn), np.mean(e_human)

print(" 事例の数 | 学んだ数の誤差 | 人が決めた数の誤差 | 学んだほうが当たった割合")
rows = {}
for n in [3, 4, 6, 10, 20, 40]:
    wins, L, Hm = 0, [], []
    for rep in range(4000):
        s = rng.uniform(2, 10, n)
        y = C_TRUE * s + rng.normal(0, NOISE, n)
        l, h = loo_errors(s, y); L.append(l); Hm.append(h); wins += l < h
    rows[n] = (np.mean(L), np.mean(Hm), wins / 4000)
    print(f"   {n:>3}    |    {rows[n][0]:7.2f}    |      {rows[n][1]:7.2f}       |   {rows[n][2]:.2f}")
assert rows[3][0] > rows[3][1]          # 事例が少ないと、人が決めた数のほうが当たる
assert rows[40][0] < rows[40][1]        # 事例が多いと、学んだ数のほうが当たる
print("→ どこで入れ替わるかは、真の数とノイズの大きさで変わる。だから、過去の数で確認してから決める。")
print("OK")
