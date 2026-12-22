import io
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f]
if not fp: fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f]
fm.fontManager.addfont(fp[0]); plt.rcParams['font.family']=fm.FontProperties(fname=fp[0]).get_name()
BG='#0d1b2a'; GLOW='#7fe3ff'; GOLD='#ffc861'; TXT='#e8f1f8'; DIM='#5f7a91'
s=np.linspace(-2.25,2.25,2000); c=s**3-3*s
low=s<=-1; mid=(s>=-1)&(s<=1); up=s>=1
fig,ax=plt.subplots(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
for w,a in [(16,0.06),(10,0.10),(6,0.18)]:
    ax.plot(c[low],s[low],color=GLOW,lw=w,alpha=a,solid_capstyle='round'); ax.plot(c[up],s[up],color=GLOW,lw=w,alpha=a,solid_capstyle='round')
ax.plot(c[low],s[low],color=GLOW,lw=3.2); ax.plot(c[up],s[up],color=GLOW,lw=3.2)
ax.plot(c[mid],s[mid],color=DIM,lw=2,ls=(0,(5,5)))
def arr(p,q,col,rad=0.0,lw=3):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=28,color=col,lw=lw,connectionstyle=f'arc3,rad={rad}'))
# travel arrows along branches
arr((-4.9,-2.45),(-2.9,-2.22),GOLD,0.0)   # forward on lower
arr((4.9,2.45),(2.9,2.22),GOLD,0.0)       # back on upper
# jumps
arr((2,-1),(2,1.93),GOLD,0.0,3.5)
arr((-2,1),(-2,-1.93),GOLD,0.0,3.5)
for x,y in [(2,-1),(-2,1)]:
    ax.plot(x,y,'o',ms=13,color=BG,mec=GLOW,mew=3)
kw=dict(color=TXT,fontsize=20)
ax.text(-0.6,-2.35,'行き：条件を右へ動かすと、\n状態は下の道を進む',ha='left',va='top',**kw)
ax.text(0.6,2.35,'帰り：条件を左へ戻しても、\n状態は上の道に残る',ha='right',va='bottom',**kw)
ax.text(2.18,0.45,'折れ目で\n上の道へ跳ぶ',ha='left',va='center',color=GOLD,fontsize=19)
ax.text(-2.18,-0.45,'もう一方の折れ目で\n下の道へ跳び戻る',ha='right',va='center',color=GOLD,fontsize=19)
ax.text(2,-1.28,'折れ目',ha='center',va='top',color=GLOW,fontsize=18)
ax.text(-2,1.28,'折れ目',ha='center',va='bottom',color=GLOW,fontsize=18)
ax.text(0.2,-0.95,'（真ん中の点線の道には、\n状態はとどまれない）',ha='center',va='center',color='#8aa3b8',fontsize=15)
ax.annotate('',xy=(5.3,-3.05),xytext=(-5.3,-3.05),arrowprops=dict(arrowstyle='-|>',color=TXT,lw=1.6,mutation_scale=20))
ax.annotate('',xy=(-5.3,3.0),xytext=(-5.3,-3.05),arrowprops=dict(arrowstyle='-|>',color=TXT,lw=1.6,mutation_scale=20))
ax.text(5.3,-3.25,'条件',ha='right',va='top',**kw); ax.text(-5.15,3.0,'状態',ha='left',va='top',**kw)
ax.text(0,3.35,'運河のＳ字　行きと帰りで、跳ぶ場所が違う',ha='center',va='center',color=TXT,fontsize=26,fontweight='bold')
ax.set_xlim(-5.6,5.6); ax.set_ylim(-3.7,3.65); ax.axis('off')
plt.subplots_adjust(0,0,1,1)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); clean=Image.frombytes(im.mode,im.size,im.tobytes())
clean.save('tw_SEC05_canal_s.jpg',quality=95)
print(clean.size)
