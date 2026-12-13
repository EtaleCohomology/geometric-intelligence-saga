"""yk_py10_why_separate.py
エピローグとユキの報告書の数を確認する。
1. Companion のチェック2の目安 100 x 2^d と、X社の6,000点との比
2. 下の網の目で決める数（5本の線 x (6つの係数 + 1つの定数) = 35）
3. 観察が同じでも、介入の答えは違う（エアコンとアイスクリームの例）
4. 1次式の回帰の予測の誤差の増え分は、およそ (決める数) / (データの点の数) に比例する
"""
import numpy as np

# --- 1. チェック2の目安 ---
def need(d): return 100 * 2**d
table = {d: need(d) for d in (6, 8, 10, 20, 30)}
for d, n in table.items(): print(f"{d:2d}次元: {n:,}点")
assert table[6] == 6_400 and table[8] == 25_600 and table[10] == 102_400
assert table[20] == 104_857_600 and table[30] == 107_374_182_400
X = 50 * 10 * 12                       # 50の店舗 x 10年 x 12か月
assert X == 6_000
print(f"X社 {X:,}点: 6次元の目安の {X/need(6):.0%}, 10次元の目安の {X/need(10):.1%}")
assert round(X/need(6), 2) == 0.94 and round(X/need(10), 3) == 0.059

# --- 2. 下の網の目で決める数 ---
edges, coords = 5, 6
p = edges * (coords + 1)
assert p == 35
print("下の網の目で決める数:", p)

# --- 3. 観察が同じでも、介入の答えは違う ---
# モデルA：暑さ H が、エアコンの売上 AC とアイスクリームの売上 IC の両方を動かす（潜在因子）
# モデルB：エアコンの売上 AC が、アイスクリームの売上 IC を直接動かす
# どちらも、AC と IC は平均0、分散1、相関 r の正規分布になるように数を選ぶ。
rng = np.random.default_rng(10)
N = 1_000_000
a = b = np.sqrt(0.6); r = a * b        # r = 0.6
H = rng.standard_normal(N)
ACa = a*H + np.sqrt(1-a*a)*rng.standard_normal(N)
ICa = b*H + np.sqrt(1-b*b)*rng.standard_normal(N)
ACb = rng.standard_normal(N)
ICb = r*ACb + np.sqrt(1-r*r)*rng.standard_normal(N)
ca, cb = np.corrcoef(ACa, ICa)[0,1], np.corrcoef(ACb, ICb)[0,1]
print(f"観察の相関  A: {ca:.3f}  B: {cb:.3f}")
assert abs(ca - r) < 0.005 and abs(cb - r) < 0.005
# 介入：会社がエアコンを値下げして、エアコンの売上を 1（標準偏差1つ分）だけ増やす
ICa_do = b*H + np.sqrt(1-b*b)*rng.standard_normal(N)          # A では IC の決まり方は変わらない
ICb_do = r*(ACb+1) + np.sqrt(1-r*r)*rng.standard_normal(N)    # B では AC を通じて IC が動く
da, db = ICa_do.mean() - ICa.mean(), ICb_do.mean() - ICb.mean()
print(f"介入のあとのアイスクリームの売上の変化  A: {da:+.3f}  B: {db:+.3f}")
assert abs(da) < 0.01 and abs(db - r) < 0.01

# --- 4. 1次式の回帰の誤差と、決める数 / データの点の数 ---
def excess_mse(n, p, reps=200, sigma=1.0):
    out = []
    for _ in range(reps):
        Xtr = rng.standard_normal((n, p)); beta = rng.standard_normal(p)
        y = Xtr @ beta + sigma*rng.standard_normal(n)
        bh, *_ = np.linalg.lstsq(Xtr, y, rcond=None)
        out.append(np.sum((bh - beta)**2))      # 新しい点での予測の誤差の増え分の期待値（説明変数の分散が1のとき）
    return np.mean(out)
for n in (500, 2_000, 6_000):
    e = excess_mse(n, p)
    theory = p / (n - p - 1)
    print(f"点の数 {n:5d}: 誤差の増え分 {e:.4f}  理論 p/(n-p-1) = {theory:.4f}  p/n = {p/n:.4f}")
    assert abs(e/theory - 1) < 0.1
print("すべての確認に通った")
