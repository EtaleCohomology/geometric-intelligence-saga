import io
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f] or [f for f in fm.findSystemFonts() if 'NotoSansCJK' in f]
fm.fontManager.addfont(fp[0]); plt.rcParams['font.family']=fm.FontProperties(fname=fp[0]).get_name()
BG='#dfe3e8'; G='#0a7fa8'; GOLD='#c98200'; T='#1b2a3a'; D='#5b6b7a'; OR='#e0661b'; BL='#2f6fd6'; GR='#9aa5b1'
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
fig.text(0.5,0.945,'２つの帰り道　規制が元に戻ったとき、売上はどの道を通って帰ってくるか',ha='center',color=T,fontsize=27,fontweight='bold')
def arr(ax,p,q,col,ls='-',lw=3,rad=0):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=26,color=col,lw=lw,ls=ls,connectionstyle=f'arc3,rad={rad}'))
# Left: as Lin drew (time order)
a=fig.add_axes([0.06,0.14,0.50,0.66]); a.set_facecolor(BG)
for sp in a.spines.values(): sp.set_visible(False)
a.set_xlim(-0.3,2.45); a.set_ylim(72,107); a.set_yticks([80,85,100]); a.tick_params(colors=D,labelsize=20,length=0)
a.set_xticks([0,1,2]); a.set_xticklabels(['規制導入前','規制発動中','規制緩和後'],color=T,fontsize=20)
for y in [80,85,100]: a.axhline(y,color=GR,lw=0.8,alpha=0.6)
a.axhline(72,color=T,lw=1.5)
a.plot([0,1],[100,80],color=G,lw=4); a.plot([0,1],[100,80],'o',ms=12,color=G)
a.text(0.38,93.5,'行き',color=G,fontsize=22)
arr(a,(1,80),(1.97,99.5),OR,'--')
arr(a,(1,80),(1.97,80),BL,'--')
a.plot(2,85,'o',ms=15,color=T)
a.text(1.05,101.5,'１つ目の帰り道\n来た道をそのまま戻る（財務部門）',color=OR,fontsize=18,va='bottom')
a.text(1.05,78.3,'２つ目の帰り道\nその場に残る（リスク管理部門）',color=BL,fontsize=18,va='top')
a.text(2.07,85,'実際の85\n２本の線の間',color=T,fontsize=18,va='center')
fig.text(0.31,0.825,'リンがホワイトボードに引いた２本の点線',ha='center',color=D,fontsize=19)
# Right: same story by strength of regulation, and the canal S
b=fig.add_axes([0.63,0.14,0.34,0.66]); b.set_facecolor(BG)
for sp in b.spines.values(): sp.set_visible(False)
b.set_xticks([]); b.set_yticks([])
s=np.linspace(-2.2,2.2,800); c=s**3-3*s
b.plot(c[s<=-1],-s[s<=-1],color=G,lw=4); b.plot(c[s>=1],-s[s>=1],color=G,lw=4)
b.plot(c[(s>-1)&(s<1)],-s[(s>-1)&(s<1)],color=GR,lw=2,ls=(0,(4,4)))
arr(b,(-3.8,2.45),(-1.2,2.2),G)       # going: regulation stronger, sales on upper branch moving right
arr(b,(2,1),(2,-1.9),G)               # drop at fold
arr(b,(3.8,-2.45),(1.2,-2.2),OR,'--') # return on lower branch to the left
arr(b,(-2,-1),(-2,1.9),OR,'--')       # jump back up at other fold
b.annotate('',xy=(4.6,-3.3),xytext=(-4.6,-3.3),arrowprops=dict(arrowstyle='-|>',color=T,lw=1.5))
b.annotate('',xy=(-4.6,3.1),xytext=(-4.6,-3.3),arrowprops=dict(arrowstyle='-|>',color=T,lw=1.5))
b.text(4.6,-3.45,'規制の強さ',ha='right',va='top',color=T,fontsize=18); b.text(-4.4,3.1,'売上',va='top',color=T,fontsize=18)
b.text(-2.5,2.6,'行き',ha='center',color=G,fontsize=20); b.text(2.5,-2.75,'帰り',ha='center',va='top',color=OR,fontsize=20)
b.set_xlim(-4.8,4.8); b.set_ylim(-3.9,3.2)
fig.text(0.80,0.83,'カイト：「これ、運河のＳ字に似ている。\n行きと帰りで、道が違う」',ha='center',va='center',color=D,fontsize=18)
fig.text(0.80,0.06,'リン：「形は候補、よ」',ha='center',color=T,fontsize=20)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('tw_SEC11_two_return_paths_s.jpg',quality=95)
