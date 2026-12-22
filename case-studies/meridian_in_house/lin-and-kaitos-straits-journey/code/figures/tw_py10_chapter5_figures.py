import io
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
BG='#dfe3e8';T='#1b2a3a';D='#5b6b7a';L='#0a7fa8';OR='#e0661b';BL='#2f6fd6';AC='#c98200'
def save(fig,name):
    buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0); im=Image.open(buf).convert('RGB')
    Image.frombytes(im.mode,im.size,im.tobytes()).save(name,quality=95)
# ---- SEC16
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
fig.text(0.5,0.93,'同じ５でも、来た道で場所が決まる',ha='center',fontsize=32,fontweight='bold',color=T)
fig.text(0.5,0.875,'リン「同じ５でも、来た道で答えが変わるのね」',ha='center',fontsize=19,color=D)
ax=fig.add_axes([0.15,0.16,0.56,0.64]); ax.set_facecolor(BG)
for s in ['top','right']: ax.spines[s].set_visible(False)
for s in ['left','bottom']: ax.spines[s].set_color(D)
yA,yB=1.0,0.0
ax.plot([0,7],[yB,yB],color=BL,lw=5); ax.plot([3,10],[yA,yA],color=OR,lw=5)
ax.plot([7,10],[yB,yB],color=BL,lw=2,ls=':'); ax.plot([0,3],[yA,yA],color=OR,lw=2,ls=':')
ax.add_patch(FancyArrowPatch((7,0.05),(7,0.95),arrowstyle='-|>',mutation_scale=30,color=OR,lw=3))
ax.add_patch(FancyArrowPatch((3,0.95),(3,0.05),arrowstyle='-|>',mutation_scale=30,color=BL,lw=3))
ax.text(7.15,0.5,'７を越えると\n別の国へ移る',fontsize=18,color=OR,va='center')
ax.text(2.85,0.5,'３を下回ると\nこちらへ戻る',fontsize=18,color=BL,va='center',ha='right')
ax.axvline(5,color=D,lw=2,ls='--',ymin=0.05,ymax=0.95)
ax.plot([5],[yA],'o',ms=20,color=OR,mec=T,mew=2); ax.plot([5],[yB],'o',ms=20,color=BL,mec=T,mew=2)
ax.text(5,-0.32,'いまの点数　５',ha='center',fontsize=19,color=T,fontweight='bold')
ax.set_xlim(0,10); ax.set_ylim(-0.45,1.35); ax.set_yticks([yB,yA])
ax.set_yticklabels(['カルヴェインから\n仕入れる','別の国から\n仕入れる'],fontsize=17,color=T)
ax.set_xticks(range(0,11)); ax.tick_params(axis='x',labelsize=16,colors=T)
ax.set_xlabel('規制の厳しさの点数（０〜10）',fontsize=19,color=T,labelpad=10)
side=fig.add_axes([0.73,0.16,0.25,0.64]); side.axis('off'); side.set_xlim(0,1); side.set_ylim(0,1)
side.text(0,0.93,'来た道の印（mark）',fontsize=21,fontweight='bold',color=T)
side.text(0,0.70,'最後に越えたのが７\n→ 別の国にいる',fontsize=19,color=OR,linespacing=1.5)
side.text(0,0.44,'最後に越えたのが３\n→ こちらにいる',fontsize=19,color=BL,linespacing=1.5)
side.text(0,0.10,'取引先ごとに印を１つ\n覚えておけば、場所は\n１つに決まる',fontsize=17,color=T,linespacing=1.5)
fig.text(0.98,0.03,'数は説明のための架空の数',ha='right',fontsize=13,color=D)
save(fig,'tw_SEC16_mark_thresholds.jpg')
# ---- SEC17 jagged
rng=np.random.default_rng(7)
n=365*24
x=np.cumsum(rng.normal(0,1,n)); x=100+ (x-x.mean())/x.std()*12
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
fig.text(0.5,0.93,'拡大しても、ギザギザが消えない',ha='center',fontsize=32,fontweight='bold',color=T)
fig.text(0.5,0.875,'カイト「拡大しても、揺れの形が変わらない」',ha='center',fontsize=19,color=D)
spans=[(0,n,'１年分'),(n//2,n//2+n//12,'１か月分'),(n//2+n//48,n//2+n//48+n//52,'１週間分')]
cols=[L,OR,BL]
for i,((a,b,lab),c) in enumerate(zip(spans,cols)):
    ax=fig.add_axes([0.05+i*0.32,0.18,0.255,0.6]); ax.set_facecolor('#eef1f4')
    seg=x[a:b]; step=max(1,len(seg)//1500)
    ax.plot(np.arange(len(seg))[::step],seg[::step],color=c,lw=1.6)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(D)
    ax.set_title(lab,fontsize=22,color=T,pad=10)
    if i<2:
        fig.text(0.05+i*0.32+0.2625,0.48,'拡大→',fontsize=17,color=D,va='center')
fig.text(0.5,0.1,'ある取引先の受注の動き（架空のデータ）',ha='center',fontsize=18,color=T)
fig.text(0.98,0.03,'数は説明のための架空の数',ha='right',fontsize=13,color=D)
save(fig,'tw_SEC17_jagged_orders.jpg')
