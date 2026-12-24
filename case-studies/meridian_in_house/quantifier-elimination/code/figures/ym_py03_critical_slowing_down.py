# -*- coding: utf-8 -*-
"""
『量化子の消去』の図：崩壊の手前で、揺れは戻りにくく、大きくなる（第5章）。１次の自己回帰モデルの分散の倍率 1／(1 − a²) と、２本の時系列の例

動かし方：python ym_py03_critical_slowing_down.py
同じフォルダに JPEG の画像を書き出す。日本語の表示には Noto Sans CJK のフォントが必要。
"""
import io, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
BG='#dfe3e8';T='#1b2a3a';D='#5b6b7a';L='#0a7fa8';OR='#e0661b';BL='#2f6fd6';AC='#c98200'
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
fig.text(0.05,0.92,'崩壊の手前で、揺れは戻りにくく、大きくなる（１次の自己回帰モデル）',fontsize=26,fontweight='bold',color=T)
ax=fig.add_axes([0.06,0.14,0.38,0.66]); ax.set_facecolor(BG)
a=np.linspace(0,0.995,400); ax.plot(a,1/(1-a**2),color=L,lw=4); ax.set_yscale('log')
for v in (0.5,0.9,0.99):
    y=1/(1-v*v); ax.plot(v,y,'o',ms=13,color=OR,zorder=4)
    ax.annotate(f'a＝{v}\n約{y:.2f}倍' if v<0.99 else f'a＝{v}\n約{y:.1f}倍',(v,y),(v-0.33,y*1.6),fontsize=16,color=T,arrowprops=dict(arrowstyle='->',color=D))
ax.set_xlabel('前の時刻の値を引き継ぐ割合 a',fontsize=18,color=T); ax.set_ylabel('揺れの大きさ（分散）の倍率',fontsize=18,color=T)
ax.tick_params(labelsize=14,colors=T)
for s in ax.spines.values(): s.set_color(D)
rng=np.random.default_rng(3); e=rng.normal(size=300)
def ar(a):
    x=np.zeros(300)
    for t in range(1,300): x[t]=a*x[t-1]+e[t]
    return x
for i,(av,col) in enumerate([(0.5,BL),(0.95,OR)]):
    bx=fig.add_axes([0.53,0.50-0.36*i,0.43,0.28]); bx.set_facecolor(BG)
    bx.plot(ar(av),color=col,lw=1.8); bx.set_ylim(-9,9); bx.set_yticks([]); bx.set_xticks([])
    bx.axhline(0,color=D,lw=1)
    for s in bx.spines.values(): s.set_color(D)
    bx.set_title(f'a＝{av}：'+('すぐ０に戻る' if av==0.5 else 'なかなか戻らず、大きく揺れる'),fontsize=18,color=T,loc='left')
fig.text(0.53,0.07,'右の２本は、同じ揺らぎ（乱数）から作った例。時間は左から右へ進む',fontsize=14,color=D)
fig.text(0.06,0.04,'次の値 ＝ a × 前の値 ＋ 揺らぎ。揺れの大きさは、揺らぎの大きさの 1／(1 − a²) 倍になる',fontsize=15,color=D)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('ym_c05_critical_slowing_down.jpg',quality=95)
