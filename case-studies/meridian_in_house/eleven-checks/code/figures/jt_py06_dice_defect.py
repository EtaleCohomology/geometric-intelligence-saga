"""『十一の点検』第5章：サイコロの角に集まる曲率（デカルトの定理）。

多面体の各頂点で、まわりの面の角度を足して 360 度から引いたものが、その角の「足りない角度」。
凸な多面体なら、すべての頂点の足りない角度を足すと、いつも 720 度（4π）になる。
なめらかな球の曲率を全部足した値（ガウス＝ボネの定理）と同じ。
"""
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
# (名前, 頂点の数, １つの頂点に集まる面の数, 面の内角)
solids = [("正四面体", 4, 3, 60), ("立方体（サイコロ）", 8, 3, 90), ("正八面体", 6, 4, 60),
          ("正十二面体", 20, 3, 108), ("正二十面体", 12, 5, 60)]
totals = []
for name, V, k, ang in solids:
    defect = 360 - k * ang
    total = V * defect
    totals.append(total)
    print(f"{name}：１つの角の足りない角度 {defect} 度 × 角 {V} 個 = {total} 度")
    assert total == 720
print("ガウス＝ボネ：球の曲率の合計 4π =", round(np.degrees(4 * np.pi)), "度")

fig, ax = plt.subplots(figsize=(7.4, 4.0))
names = [s[0] for s in solids]
defects = [360 - s[2] * s[3] for s in solids]
ax.bar(names, totals, color="#2b7bb9")
for i, (dft, s) in enumerate(zip(defects, solids)):
    ax.text(i, 735, f"{dft}度 × {s[1]}", ha="center", fontsize=9)
ax.axhline(720, color="#c0392b", ls="--")
ax.set_ylim(0, 820)
ax.set_ylabel("足りない角度の合計（度）")
ax.set_title("どの凸な多面体でも、角の足りない角度の合計は 720 度")
save(fig, "jt_py06_dice_defect.jpg")
