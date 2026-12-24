# -*- coding: utf-8 -*-
"""
『量化子の消去』の図：均衡多様体を真横から見る（第3章）。初期の資源の配り方を１本の線上で動かしたときの、均衡価格の折れ目の模式図

動かし方：python ym_py02_folded_equilibrium.py
同じフォルダに JPEG の画像を書き出す。日本語の表示には Noto Sans CJK のフォントが必要。
"""
import io, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
BG='#dfe3e8';T='#1b2a3a';D='#5b6b7a';L='#0a7fa8';OR='#e0661b';BL='#2f6fd6';AC='#c98200'
# 均衡の曲線：価格 p に対して、配り方 w = (p-2)^3 - 1.2(p-2) + 5
p=np.linspace(0.75,3.25,400); w=(p-2)**3-1.2*(p-2)+5
pc=2+np.sqrt(0.4); wl=(pc-2)**3-1.2*(pc-2)+5; wh=10-wl   # 折れ目
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
ax=fig.add_axes([0.08,0.13,0.6,0.7]); ax.set_facecolor(BG)
ax.axvspan(wl,wh,color=AC,alpha=0.18)
ax.plot(w,p,color=L,lw=4)
w0=5.0; ps=np.roots([1,0,-1.2,-(w0-5)])+2
ax.axvline(w0,color=D,lw=2,ls='--')
for q in ps.real: ax.plot(w0,q,'o',ms=14,color=OR,zorder=4)
for (x,y) in [(wl,pc),(wh,4-pc)]: ax.plot(x,y,'o',ms=16,mfc=BG,mec=BL,mew=3,zorder=5)
ax.annotate('折れ目',(wl,pc),(wl-1.25,pc+0.35),fontsize=20,color=BL,arrowprops=dict(arrowstyle='->',color=BL,lw=2))
ax.annotate('折れ目',(wh,4-pc),(wh+0.35,4-pc-0.45),fontsize=20,color=BL,arrowprops=dict(arrowstyle='->',color=BL,lw=2))
ax.text(w0+0.08,2.05,'この配り方では\n均衡が３つ',fontsize=17,color=OR,va='center')
ax.text((wl+wh)/2,3.42,'均衡が３つある範囲',ha='center',fontsize=17,color=AC,bbox=dict(fc='#e6dcc8',ec='none',pad=3))
ax.set_xlabel('初期の資源の配り方（１本の線上で動かしたもの）',fontsize=19,color=T)
ax.set_ylabel('均衡価格',fontsize=19,color=T)
ax.set_xlim(3.3,6.7); ax.set_ylim(0.7,3.55); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_color(D)
fig.text(0.08,0.91,'均衡多様体を真横から見る',fontsize=30,fontweight='bold',color=T)
fig.text(0.72,0.78,'読み方',fontsize=22,fontweight='bold',color=T)
fig.text(0.72,0.73,'・線上の点が、１つの均衡\n  （配り方と、そのときの価格の組）\n\n・縦の点線と線が交わる数が、\n  その配り方での均衡の数\n\n・配り方を左へ動かし、左の折れ目を\n  越えると、上の２つの均衡が\n  ぶつかって消える\n\n・どこへ移るかは、価格の動き方を\n  別に決めないと分からない',fontsize=17,color=T,linespacing=1.45,va='top')
fig.text(0.08,0.04,'模式図。実際の均衡多様体は、配り方の次元と同じ次元をもつ、なめらかな形になる（バラスコ）',fontsize=15,color=D)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('ym_c03_folded_equilibrium.jpg',quality=95)
