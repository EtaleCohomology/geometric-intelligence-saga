"""
yk_py02  99.5% VaR と期待ショートフォール（ES）
本文：第2章「３人の前で」の地の文

損失 L のシナリオを N 通り計算し、小さい順に並べる。
  99.5% VaR = 小さいほうから数えて 0.995*N 番目の損失（ここでは順序統計量で定義）
  99.5% ES  = VaR を超えた（上位 0.5% の）損失の平均
前半は本文の数の例。後半は、損失の分布を仮に対数正規分布と置いて、
シナリオの数を増やすとシナリオから計算した値が理論の値に近づくことを確認する。
"""
import numpy as np
from scipy import stats

def var_es(losses, level=0.995):
    x = np.sort(np.asarray(losses))
    n = len(x)
    m = int(round(n * (1 - level)))        # 上位の本数
    var = x[n - m - 1]                     # 上位 m 本を除いた最大値 = 0.995N 番目
    es = x[n - m:].mean()
    return var, es

# --- 本文の数（単位：億円） ---
rng = np.random.default_rng(0)
base = rng.uniform(0, 75, size=994)              # 残りの 994 通り（75億円未満）
losses = np.concatenate([base, [75, 80, 85, 90, 100, 120]])
assert len(losses) == 1000
v, e = var_es(losses)
print(f"99.5% VaR = {v:.0f} 億円, ES = {e:.0f} 億円")
assert v == 75 and e == 95

# --- 対数正規分布での確認 ---
s, scale = 0.8, 20.0
dist = stats.lognorm(s, scale=scale)
var_true = dist.ppf(0.995)
es_true = dist.expect(lambda t: t, lb=var_true) / 0.005
for N in [1000, 10000, 200000]:
    v, e = var_es(dist.rvs(size=N, random_state=rng))
    print(f"N={N:>6}: VaR {v:6.1f}（理論 {var_true:.1f}）  ES {e:6.1f}（理論 {es_true:.1f}）")
v, e = var_es(dist.rvs(size=200000, random_state=rng))
assert abs(v - var_true) / var_true < 0.05 and abs(e - es_true) / es_true < 0.05
assert e > v
print("OK")
