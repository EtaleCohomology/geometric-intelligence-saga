import io
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f] or [f for f in fm.findSystemFonts() if 'NotoSansCJK' in f]
fm.fontManager.addfont(fp[0]); JP=fm.FontProperties(fname=fp[0]).get_name(); plt.rcParams['font.family']=JP
BG='#0d1b2a'; G='#7fe3ff'; GOLD='#ffc861'; T='#e8f1f8'; D='#8aa3b8'; PINK='#ff9bb3'
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
ax=fig.add_axes([0.03,0.08,0.55,0.78]); ax.set_facecolor(BG); ax.axis('off')
s=np.linspace(-2.25,2.25,2000); c=s**3-3*s
ax.fill_between([-2,2],-2.75,2.75,color=G,alpha=0.07)
ax.text(0,-3.05,'状態が２つありうる範囲',ha='center',color=D,fontsize=15)
for w,a in [(14,0.06),(8,0.13)]:
    ax.plot(c[s<=-1],s[s<=-1],color=G,lw=w,alpha=a); ax.plot(c[s>=1],s[s>=1],color=G,lw=w,alpha=a)
ax.plot(c[s<=-1],s[s<=-1],color=G,lw=3); ax.plot(c[s>=1],s[s>=1],color=G,lw=3)
ax.plot(c[(s>-1)&(s<1)],s[(s>-1)&(s<1)],color=D,lw=1.6,ls=(0,(4,4)))
for x,lab,ha in [(2,'右のしきい値\nここを越えたら\n印は「上」',  'left'),(-2,'左のしきい値\nここを越えたら\n印は「下」','right')]:
    ax.plot([x,x],[-2.7,2.7],color=GOLD,lw=1.6,ls=(0,(6,4)))
    ax.text(x+(0.12 if ha=='left' else -0.12),1.0 if ha=='left' else -1.0,lab,ha=ha,va='center',color=GOLD,fontsize=14)
# same condition c=0: two states
up=np.sqrt(3); lo=-np.sqrt(3)
ax.plot([0,0],[lo,up],color=T,lw=1,ls=':')
ax.plot(0,up,'o',ms=14,color=PINK,mec=T,mew=1.5); ax.plot(0,lo,'o',ms=14,color=PINK,mec=T,mew=1.5)
ax.text(-2.15,up+0.55,'印が「上」なら、上の道',ha='right',color=PINK,fontsize=15)
ax.text(2.15,lo-0.35,'印が「下」なら、下の道',ha='left',color=PINK,fontsize=15,va='top')
ax.text(0.12,0.05,'同じ条件',color=T,fontsize=13)
ax.annotate('',xy=(5.2,-2.75),xytext=(-5.2,-2.75),arrowprops=dict(arrowstyle='-|>',color=T,lw=1.3))
ax.annotate('',xy=(-5.2,2.85),xytext=(-5.2,-2.75),arrowprops=dict(arrowstyle='-|>',color=T,lw=1.3))
ax.text(5.2,-2.85,'条件',ha='right',va='top',color=T,fontsize=15); ax.text(-5.05,2.85,'状態',va='top',color=T,fontsize=15)
ax.set_xlim(-5.4,5.4); ax.set_ylim(-3.3,3.0)
# code box
bx=fig.add_axes([0.60,0.2,0.38,0.58]); bx.axis('off'); bx.set_xlim(0,1); bx.set_ylim(0,1)
bx.add_patch(FancyBboxPatch((0,0),1,1,boxstyle='round,pad=0.02,rounding_size=0.03',fc='#13263a',ec=G,lw=1.5))
code=['def mark(c, last):','    if c >= 2:','        last = "up"','    if c <= -2:','        last = "down"','    return last']
cm=['','# 右のしきい値を越えた','# 印は「上」','# 左のしきい値を越えた','# 印は「下」','# 覚えるのは、この１つだけ']
for i,(l,k) in enumerate(zip(code,cm)):
    y=0.86-i*0.135
    bx.text(0.05,y,l,family='DejaVu Sans Mono',color=T,fontsize=15,va='center')
    if k: bx.text(0.52,y,k,color=D,fontsize=12.5,va='center')
bx.text(0.5,-0.1,'c は条件、last は最後に越えたしきい値の印',ha='center',va='top',color=D,fontsize=13)
fig.text(0.5,0.955,'mark　来た道の印',ha='center',va='center',color=T,fontsize=26,fontweight='bold')
fig.text(0.5,0.905,'同じ条件で状態が２つありうるときは、最後にどちらのしきい値を越えたかを１つ覚えておく。そうすれば、状態は１つに決まる',ha='center',va='center',color=D,fontsize=14.5)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('tw_SEC07_mark.jpg',quality=95)
