import io
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f] or [f for f in fm.findSystemFonts() if 'NotoSansCJK' in f]
fm.fontManager.addfont(fp[0]); plt.rcParams['font.family']=fm.FontProperties(fname=fp[0]).get_name()
BG='#0d1b2a'; G='#7fe3ff'; GOLD='#ffc861'; T='#e8f1f8'; D='#8aa3b8'
fig,axs=plt.subplots(2,3,figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
def setup(ax,title,sub):
    ax.set_facecolor(BG); ax.axis('off')
    ax.set_title(title,color=T,fontsize=17,pad=6,fontweight='bold')
    ax.text(0.5,-0.04,sub,transform=ax.transAxes,ha='center',va='top',color=D,fontsize=12.5)
def glow(ax,x,y,col=G,lw=2.6,ls='-'):
    if ls=='-':
        for w,a in [(10,0.07),(6,0.14)]: ax.plot(x,y,color=col,lw=w,alpha=a)
    ax.plot(x,y,color=col,lw=lw,ls=ls)
def axes(ax,xl,yl,x0,x1,y0,y1):
    ax.annotate('',xy=(x1,y0),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color=T,lw=1.2))
    ax.annotate('',xy=(x0,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color=T,lw=1.2))
    ax.text(x1,y0-0.04*(y1-y0),xl,ha='right',va='top',color=T,fontsize=12)
    ax.text(x0+0.02*(x1-x0),y1,yl,ha='left',va='top',color=T,fontsize=12)
def arr(ax,p,q,col=GOLD,ms=16):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=ms,color=col,lw=2.2))
# 1 saddle-node: equilibria of x'=r+x^2 -> x=-sqrt(-r) stable, +sqrt(-r) unstable, vanish at r=0
ax=axs[0,0]; setup(ax,'鞍点ノード分岐（saddle-node bifurcation）','条件を少しずつ変えると、ある点で、\n安定な状態が突然消える')
r=np.linspace(-1,0,300); glow(ax,r,-np.sqrt(-r)); ax.plot(r,np.sqrt(-r),color=D,lw=2,ls=(0,(4,4)))
ax.plot(0,0,'o',ms=10,color=BG,mec=GOLD,mew=2.5); ax.text(0.05,0.05,'ここで消える',color=GOLD,fontsize=12)
ax.text(-0.95,-0.78,'安定な状態',color=G,fontsize=12); ax.text(-0.95,0.62,'不安定な状態',color=D,fontsize=12)
axes(ax,'条件','状態',-1.05,0.6,-1.2,1.2); ax.set_xlim(-1.1,0.65); ax.set_ylim(-1.25,1.25)
# 2 hysteresis: time series
ax=axs[0,1]; setup(ax,'ヒステリシス（hysteresis）','条件を元に戻しても、\n元の状態には戻らない')
t=np.linspace(0,10,500); cond=np.where(t<5,t/5,2-t/5)
glow(ax,t,0.55+0.4*cond,col=D,lw=2)
state=np.where(t<4,0.05,0.42)    # jumps at cond=0.8 rising, stays (would fall back only below threshold not reached)
glow(ax,t,state-0.1)
ax.text(0.2,1.0,'条件：上げてから、元に戻す',color=D,fontsize=12)
ax.text(5.8,0.38,'状態：上がったまま',color=G,fontsize=12); ax.text(0.2,0.0,'状態',color=G,fontsize=12)
arr(ax,(4,-0.03),(4,0.29))
ax.set_xlim(-0.2,10.4); ax.set_ylim(-0.3,1.12)
ax.annotate('',xy=(10.3,-0.22),xytext=(-0.1,-0.22),arrowprops=dict(arrowstyle='-|>',color=T,lw=1.2)); ax.text(10.3,-0.25,'時間',ha='right',va='top',color=T,fontsize=12)
# 3 cusp: x^3+a x+b=0 has three roots when 4a^3+27b^2<0
ax=axs[0,2]; setup(ax,'カスプ（cusp、尖点）','２つの折れ目が１点で出会う')
a=np.linspace(-1.6,0,300); b=np.sqrt(-4*a**3/27)
ax.fill_between(a,-b,b,color=G,alpha=0.12)
glow(ax,a,b); glow(ax,a,-b)
ax.plot(0,0,'o',ms=10,color=BG,mec=GOLD,mew=2.5); ax.text(0.04,0.06,'尖点',color=GOLD,fontsize=12)
ax.text(-1.15,0.0,'状態が\n２つありうる',color=T,fontsize=12,va='center')
ax.text(-0.55,0.58,'折れ目',color=G,fontsize=12); ax.text(-0.55,-0.68,'折れ目',color=G,fontsize=12)
axes(ax,'条件１','条件２',-1.6,0.6,-0.95,0.95); ax.set_xlim(-1.65,0.65); ax.set_ylim(-1.0,1.0)
# 4 retaliation share threshold: x'=x(1-x)(x-th)
ax=axs[1,0]; setup(ax,'仕返しをする国の割合の分かれ目','割合が分かれ目より多ければ仕返しが広がり、\n少なければ消えていく')
th=0.4; ax.plot([0,1],[0,0],color=T,lw=1.5)
for xx,col in [(0,G),(1,G)]: ax.plot(xx,0,'o',ms=11,color=col)
ax.plot(th,0,'o',ms=11,color=BG,mec=GOLD,mew=2.5)
arr(ax,(0.33,0),(0.08,0),G); arr(ax,(0.47,0),(0.92,0),G)
ax.text(th,0.12,'分かれ目',ha='center',color=GOLD,fontsize=13)
ax.text(0,-0.12,'０（誰も\nしない）',ha='center',va='top',color=T,fontsize=11); ax.text(1,-0.12,'１（全部の\n国がする）',ha='center',va='top',color=T,fontsize=11)
ax.text(0.5,-0.45,'仕返しをする国の割合',ha='center',color=D,fontsize=12)
ax.set_xlim(-0.15,1.15); ax.set_ylim(-0.6,0.4)
# 5 Fisher distance
ax=axs[1,1]; setup(ax,'フィッシャーの距離','割合の変化を測る物差し。\n同じ0.1の変化でも、端のほうが遠い')
def fd(p,q): return 2*abs(np.arcsin(np.sqrt(q))-np.arcsin(np.sqrt(p)))
vals=[fd(0.01,0.11),fd(0.45,0.55)]
ax.barh([1,0],vals,color=[G,G],alpha=0.75,height=0.45)
ax.text(-0.02,1,'0.01 → 0.11',ha='right',va='center',color=T,fontsize=12.5); ax.text(-0.02,0,'0.45 → 0.55',ha='right',va='center',color=T,fontsize=12.5)
ax.text(vals[0]+0.01,1,f'{vals[0]:.2f}',va='center',color=GOLD,fontsize=13); ax.text(vals[1]+0.01,0,f'{vals[1]:.2f}',va='center',color=GOLD,fontsize=13)
ax.set_xlim(-0.3,0.62); ax.set_ylim(-0.6,1.6)
ax.text(0.15,1.5,'割合の変化（どちらも0.1）と、\nフィッシャーの距離',ha='center',va='top',color=D,fontsize=11.5)
# 6 canal S
ax=axs[1,2]; setup(ax,'運河のＳ字','行きと帰りで、跳ぶ場所が違う')
s=np.linspace(-2.2,2.2,800); c=s**3-3*s
glow(ax,c[s<=-1],s[s<=-1]); glow(ax,c[s>=1],s[s>=1]); ax.plot(c[(s>-1)&(s<1)],s[(s>-1)&(s<1)],color=D,lw=1.6,ls=(0,(4,4)))
arr(ax,(2,-1),(2,1.95)); arr(ax,(-2,1),(-2,-1.95))
axes(ax,'条件','状態',-5.2,5.2,-2.6,2.6); ax.set_xlim(-5.3,5.3); ax.set_ylim(-2.7,2.7)
fig.suptitle('canal_s フォルダの中身　この夏、倉田教授とリンとカイトが考えた数学',color=T,fontsize=22,fontweight='bold',y=0.985)
plt.subplots_adjust(left=0.04,right=0.98,top=0.88,bottom=0.1,wspace=0.18,hspace=0.55)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('tw_SEC06_canal_s_folder.jpg',quality=95)
