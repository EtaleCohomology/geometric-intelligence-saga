import io
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
BG='#dfe3e8';T='#1b2a3a';D='#5b6b7a';L='#0a7fa8';OR='#e0661b';BL='#2f6fd6';AC='#c98200'
def save(fig,name):
    buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0); im=Image.open(buf).convert('RGB')
    Image.frombytes(im.mode,im.size,im.tobytes()).save(name,quality=95)
# SEC20 three boxes
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
fig.text(0.5,0.93,'「戻らない」には、３つの箱がある',ha='center',fontsize=32,fontweight='bold',color=T)
fig.text(0.5,0.875,'２つの部門の数字を、どの箱に入れるか',ha='center',fontsize=20,color=D)
cols=[('一周の点検\n（ホロノミー）',BL,'受け渡しの決まりの\n食い違い','２つのシステムの\n「回復の割合」が\n１と０','決まりを直せば消える'),
      ('ヒステリシス',OR,'合理的な判断\n（認定試験、３年の契約）','規制の点数が７を越えると移り、\n３を下回るまで戻らない','来た道の印を\n台帳に記録する'),
      ('不可逆性',D,'戻る道がない','信頼？\nまだ、どの箱か決めない','決める前に、\n待つことの値打ちを考える')]
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,16); ax.set_ylim(0,9); ax.axis('off')
for i,(h,c,cause,here,how) in enumerate(cols):
    x0=0.7+i*5.0
    ax.add_patch(FancyBboxPatch((x0,0.7),4.6,6.7,boxstyle='round,pad=0.02,rounding_size=0.25',fc='#eef1f4',ec=c,lw=3))
    ax.text(x0+2.3,6.75,h,ha='center',va='center',fontsize=23,fontweight='bold',color=c)
    for y,lab,txt,col in [(5.35,'原因',cause,T),(3.55,'この会社では',here,T),(1.65,'扱い方',how,c)]:
        ax.text(x0+0.25,y+0.72,lab,fontsize=15,color=D)
        ax.text(x0+2.3,y,txt,ha='center',va='center',fontsize=18,color=col,linespacing=1.4)
ax.text(15.3,0.25,'倉田教授の３つの欄を、この会社に当てはめた例',ha='right',fontsize=13,color=D)
save(fig,'tw_SEC20_three_boxes.jpg')
# SEC21 two answers meet
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
fig.text(0.5,0.93,'答え合わせをしないまま、同じ場所で出会う',ha='center',fontsize=30,fontweight='bold',color=T)
a=fig.add_axes([0.13,0.24,0.35,0.56]); a.set_facecolor(BG)
s=np.linspace(0,10,200)
a.plot([0,7],[0,0],color=L,lw=3); a.plot([7,7],[0,1],color=L,lw=3,ls='--'); a.plot([7,10],[1,1],color=L,lw=3)
a.plot([10,3],[1.03,1.03],color=OR,lw=3); a.plot([3,3],[1,0],color=OR,lw=3,ls='--'); a.plot([3,0],[-0.03,-0.03],color=OR,lw=3)
a.annotate('',xy=(5.2,0),xytext=(4.2,0),arrowprops=dict(arrowstyle='->',color=L,lw=2.5))
a.annotate('',xy=(4.8,1.03),xytext=(5.8,1.03),arrowprops=dict(arrowstyle='->',color=OR,lw=2.5))
a.plot([5,5],[-0.35,1.15],color=AC,lw=2,ls=':'); a.text(8.5,0.08,'行き',fontsize=15,color=L,ha='center'); a.text(1.5,1.1,'帰り',fontsize=15,color=OR,ha='center'); a.plot([5,5],[0,1.03],'o',color=AC,ms=12)
a.text(5,1.27,'いまの点数は５。同じ５でも、２つの側がある',fontsize=14,color=AC,ha='center',va='center')
a.set_yticks([0,1]); a.set_yticklabels(['こちらの側','別の国の側'],fontsize=15,color=T)
a.set_xticks([0,3,5,7,10]); a.tick_params(axis='x',labelsize=15,colors=T)
a.set_xlabel('規制の厳しさの点数',fontsize=16,color=T); a.set_ylim(-0.35,1.45)
for sp in ['top','right']: a.spines[sp].set_visible(False)
a.set_title('リンとカイト：行きと帰りで、道が違う',fontsize=19,color=T,pad=14)
b=fig.add_axes([0.6,0.24,0.36,0.56]); b.set_facecolor(BG)
t=np.arange(0,61)
g1=np.where(t<10,0,np.where(t<20,9*np.exp(-(t-10)/2.5),0)); g1=np.where((t>=10)&(t<20),9*np.exp(-(t-10)/2.5),0)
g2=np.where(t>=10,3.0,0.0)
b.plot(t,g1,color=BL,lw=3,label='大きいが、すぐ戻る食い違い')
b.plot(t,g2,color=OR,lw=3,label='小さいが、戻らない食い違い')
b.axvspan(10,60,ymin=0,ymax=0.33,color=OR,alpha=0.15)
b.text(35,1.4,'戻らない日数',ha='center',fontsize=16,color=OR)
b.set_xlabel('日数',fontsize=16,color=T); b.set_ylabel('食い違いの大きさ',fontsize=16,color=T)
b.tick_params(labelsize=14,colors=T); b.set_ylim(0,10)
for sp in ['top','right']: b.spines[sp].set_visible(False)
b.legend(fontsize=14,frameon=False,loc='upper right')
b.set_title('ユキとジュリアン：大きさより、戻らない日数を見る',fontsize=19,color=T,pad=14)
fig.text(0.5,0.1,'同じ取引先の、同じ「戻らない」を、２つの側から見ている',ha='center',fontsize=21,color=T,fontweight='bold')
fig.text(0.98,0.03,'数は説明のための架空の数',ha='right',fontsize=13,color=D)
save(fig,'tw_SEC21_two_answers_meet.jpg')
