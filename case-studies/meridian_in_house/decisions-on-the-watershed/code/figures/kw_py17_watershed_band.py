import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
plt.rcParams['font.family']='Noto Sans CJK JP'; plt.rcParams['axes.unicode_minus']=False
BG='#0B1630'; CY='#5FD3F3'; GD='#F4C542'; RD='#FF6B6B'; BL='#6FA8FF'; GR='#7CF29A'; TX='#E8F4FF'
fig=plt.figure(figsize=(16,9),dpi=150); fig.patch.set_facecolor(BG)
ax=fig.add_axes([0.07,0.30,0.88,0.55]); ax.set_facecolor('#101E3D')
for s in ax.spines.values(): s.set_color(CY)
x=np.linspace(0,1,400); v=x*(1-x)*(4*x-2)
ax.axhline(0,color=TX,lw=2)
ax.axvspan(0.40,0.60,color=GD,alpha=0.16)
ax.plot([0.5],[0],'o',ms=14,color=GD,mec=TX,zorder=5)
ax.plot([0,1],[0,0],'o',ms=12,color=TX,zorder=5)
for x0,x1,c in ((0.42,0.08,BL),(0.58,0.92,RD)):
    ax.add_patch(FancyArrowPatch((x0,-0.012),(x1,-0.012),arrowstyle='-|>',mutation_scale=28,color=c,lw=3.5))
ax.text(0.25,-0.035,'分かれ目より小さいうちは\n放っておいても仕返しは消えていく',color=BL,fontsize=14,ha='center',va='top')
ax.text(0.75,-0.035,'分かれ目を越えると\n一気に広がる',color=RD,fontsize=14,ha='center',va='top')
ax.text(0.5,0.105,'推定した分かれ目の幅',color=GD,fontsize=13,ha='center')
ax.annotate('分かれ目（この架空の表では 0.5）',xy=(0.5,0),xytext=(0.5,0.075),color=GD,fontsize=13,ha='center',arrowprops=dict(arrowstyle='-|>',color=GD,lw=1.5))
# early signal
ax.plot([0.33],[0],'D',ms=12,color=GR,mec=TX,zorder=6)
ax.add_patch(FancyArrowPatch((0.24,0.0),(0.38,0.0),arrowstyle='-|>',mutation_scale=20,color=GR,lw=2.5,zorder=6))
ax.annotate('兆し：割合が分かれ目に近づいている\n越える前につかむ',xy=(0.33,0.004),xytext=(0.16,0.06),color=GR,fontsize=13,ha='center',arrowprops=dict(arrowstyle='-|>',color=GR,lw=1.5))
ax.text(0.0,0.012,'誰も仕返し\nをしない',color=TX,fontsize=11,ha='center',va='bottom')
ax.text(1.0,0.012,'みんなが\n仕返しをする',color=TX,fontsize=11,ha='center',va='bottom')
ax.set_xlim(-0.06,1.06); ax.set_ylim(-0.11,0.125); ax.set_yticks([])
ax.set_xticks([0,0.25,0.5,0.75,1]); ax.tick_params(colors=TX,labelsize=12)
ax.set_xlabel('仕返しの関税をかける国の割合',color=TX,fontsize=14)
fig.text(0.07,0.89,'仕返しが広がる割合の分かれ目',color=CY,fontsize=20)
fig.text(0.07,0.20,'顧客への提案',color=GD,fontsize=15)
fig.text(0.07,0.155,'分かれ目を越える前に兆しをつかめれば、輸出先の組み替えを提案できる',color=TX,fontsize=13)
fig.text(0.07,0.095,'注意',color=GD,fontsize=15)
fig.text(0.07,0.05,'分かれ目の 0.5 は説明のための架空の得点表から出た数。実際の分かれ目はデータから推定するしかなく、推定した分かれ目にも幅がある',color=TX,fontsize=13)
plt.savefig('kw_watershed_band.png',facecolor=BG)
