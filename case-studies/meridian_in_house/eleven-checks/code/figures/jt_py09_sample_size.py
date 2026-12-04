"""『十一の点検』エピローグ：地図の誤差を半分にするのに、点の数は何倍必要か。

多様体の推定の誤差が、点の数 n の 2/(d+2) 乗に反比例して減るとする
（Genovese ら 2012年。雑音が多様体に垂直な向きに乗る場合に、対数の分を除いて示された速さ）。
誤差を半分にするには、n を 2 の (d+2)/2 乗倍にしなければならない。定数は分からないので、倍率だけの目安。
"""
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
ds = np.arange(1, 11)
mult = 2.0 ** ((ds + 2) / 2)
for d, m in zip(ds, mult):
    print(f"次元 d = {d:2d}：点の数を {m:7.1f} 倍")
assert mult[ds == 4][0] == 8 and mult[ds == 6][0] == 16 and mult[ds == 2][0] == 4

fig, ax = plt.subplots(figsize=(6.8, 4.2))
ax.semilogy(ds, mult, "o-", color="#2b7bb9")
for d, m in zip(ds, mult):
    if d in (2, 4, 6, 10):
        ax.annotate(f"{m:.0f}倍", (d, m), textcoords="offset points", xytext=(5, -12))
ax.set_xlabel("データが実際に広がっている次元 d")
ax.set_ylabel("誤差を半分にするのに必要な、点の数の倍率（対数）")
ax.set_title("データを２倍買っても、地図の誤差は半分にならない")
save(fig, "jt_py09_sample_size.jpg")
