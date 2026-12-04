"""『十一の点検』エピローグ：１次元のワッサースタイン距離と、分布の途中の形。

１次元の分布なら、分位点（下から何割のところの値か）を比べるだけで、ワッサースタイン距離が出る。
２つの分布の「途中の分布」は、分位点を平均すれば作れる（分布の空間の中の、まっすぐな道）。
所得の分布の例は、説明のために作った架空のデータである。
"""
import numpy as np
from scipy.stats import wasserstein_distance
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
rng = np.random.default_rng(3)
a = rng.lognormal(mean=3.4, sigma=0.45, size=5000)     # ある年の所得（架空、単位は千ポンド）
b = rng.lognormal(mean=3.6, sigma=0.60, size=5000)     # 数年後の所得（架空）
q = np.linspace(0.0005, 0.9995, 2000)
qa, qb = np.quantile(a, q), np.quantile(b, q)
w_quant = np.mean(np.abs(qa - qb))
w_scipy = wasserstein_distance(a, b)
print(f"分位点の比較で出した距離: {w_quant:.3f}　scipy の値: {w_scipy:.3f}")
assert abs(w_quant - w_scipy) / w_scipy < 0.02
mid = 0.5 * (qa + qb)                                   # 途中（半分）の分布の分位点
print("途中の分布の中央値:", round(float(np.quantile(mid, 0.5)), 2),
      "（はじめ", round(float(np.median(a)), 2), "、あと", round(float(np.median(b)), 2), "）")

fig, ax = plt.subplots(figsize=(7.2, 4.2))
bins = np.linspace(0, 120, 61)
ax.hist(a, bins, density=True, alpha=0.45, color="#2b7bb9", label="はじめの分布")
ax.hist(b, bins, density=True, alpha=0.45, color="#c0392b", label="数年後の分布")
ax.hist(np.interp(rng.uniform(0.0005, 0.9995, 5000), q, mid), bins, density=True, histtype="step", lw=2,
        color="#333", label="途中の分布（分位点の平均）")
ax.set_xlabel("所得（架空、千ポンド）"); ax.set_ylabel("割合の密度")
ax.set_title(f"１次元のワッサースタイン距離 = {w_scipy:.1f}（千ポンド）")
ax.legend()
save(fig, "jt_py10_wasserstein_1d.jpg")
