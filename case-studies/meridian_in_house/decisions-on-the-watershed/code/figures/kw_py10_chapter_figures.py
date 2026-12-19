"""本文の図（第1章〜第5章）を描く。数はすべてこのコードで計算する。"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fp='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(fp)
plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
plt.rcParams['axes.unicode_minus']=False
INK='#333333'; C1='#1f6fb2'; C2='#c0392b'; C3='#d4a017'; C4='#2e8b57'; GR='#999999'
def clean(ax):
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.grid(color='#e6e6e6',lw=0.8); ax.set_axisbelow(True)

# ---- C01 鞍点ノード分岐：dx/dt = r + x^2、地面 V(x) = -r x - x^3/3 ----
fig=plt.figure(figsize=(13,8.2),dpi=150)
rs=[-1.0,-0.25,0.0,0.25]; xs=np.linspace(-1.8,1.8,400)
for i,r in enumerate(rs):
    ax=fig.add_axes([0.04+i*0.24,0.55,0.21,0.33])
    V=-r*xs-xs**3/3
    ax.plot(xs,V,color=INK,lw=2.2)
    if r<0:
        s=np.sqrt(-r)
        ax.plot(-s,-r*(-s)-(-s)**3/3+0.12,'o',ms=13,color=C1,zorder=5)
        ax.plot(s,-r*s-s**3/3,'^',ms=10,color=C2,zorder=5)
        ax.text(-s,-r*(-s)-(-s)**3/3-0.45,'谷',ha='center',color=C1,fontsize=12)
        ax.text(s,-r*s-s**3/3+0.35,'山',ha='center',color=C2,fontsize=12)
    elif r==0:
        ax.plot(0,0.12,'o',ms=13,color=C3,zorder=5)
        ax.text(0,-0.6,'谷と山が重なる',ha='center',color=C3,fontsize=11)
    else:
        ax.plot(-0.6,-r*(-0.6)-(-0.6)**3/3+0.12,'o',ms=13,color=GR,zorder=5)
        ax.annotate('',xy=(0.9,-r*0.9-0.9**3/3+0.1),xytext=(-0.45,-r*(-0.45)-(-0.45)**3/3+0.2),arrowprops=dict(arrowstyle='-|>',color=GR,lw=1.8))
        ax.text(0,0.9,'谷がない：転がり続ける',ha='center',color='#555555',fontsize=10.5)
    ax.set_title(('つまみ r ＝ '+f'{r:+.2f}').replace('-','−'),fontsize=12.5)
    ax.set_xlim(-1.8,1.8); ax.set_ylim(-1.6,1.6); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_color('#cccccc')
fig.text(0.5,0.94,'地面の形：つまみ r を上げると、谷と山が近づき、r ＝ ０で重なって消える',ha='center',fontsize=14)
ax=fig.add_axes([0.12,0.07,0.76,0.38]); clean(ax)
r=np.linspace(-1.2,0,300)
ax.plot(r,-np.sqrt(-r),color=C1,lw=3,label='谷（安定）：x ＝ −√(−r)')
ax.plot(r,np.sqrt(-r),color=C2,lw=2.5,ls='--',label='山（不安定）：x ＝ ＋√(−r)')
ax.plot(0,0,'o',ms=11,mfc='white',mec=C3,mew=2.5,zorder=5)
ax.annotate('分岐の点（折れ目）r ＝ ０',xy=(0,0),xytext=(0.12,0.65),fontsize=11,color='#8a6d00',arrowprops=dict(arrowstyle='->',color=C3))
ax.axvspan(0,0.6,color='#f2f2f2',zorder=0); ax.text(0.3,0.25,'止まる場所がない',ha='center',fontsize=11,color='#666666')
ax.set_xlim(-1.2,0.6); ax.set_ylim(-1.25,1.25)
ax.set_xlabel('つまみ r',fontsize=12); ax.set_ylabel('止まる場所 x',fontsize=12)
ax.legend(loc='lower right',fontsize=10.5,frameon=False)
ax.set_title('止まる場所の図：dx/dt ＝ r ＋ x²（鞍点ノード分岐）',fontsize=13)
fig.savefig('kw_c01_saddle_node.png'); plt.close(fig)

# ---- C02 運河のＳ字：dx/dt = r + x - x^3 ----
def settle(x,r,steps=4000,dt=0.01):
    for _ in range(steps): x+=dt*(r+x-x**3)
    return x
rgrid=np.round(np.arange(-1.0,1.0001,0.05),2)
x=-1.3; up=[]
for rr in rgrid: x=settle(x,rr); up.append(x)
dn=[]
for rr in rgrid[::-1]: x=settle(x,rr); dn.append(x)
dn=dn[::-1]
rf=2/(3*np.sqrt(3)); xf=1/np.sqrt(3)
assert abs(rf-0.3849)<1e-4
fig,ax=plt.subplots(figsize=(11.5,7.2),dpi=150); clean(ax)
xx=np.linspace(-1.35,1.35,600); rr=xx**3-xx
st=np.abs(xx)>xf
ax.plot(np.where(xx<-xf,rr,np.nan),np.where(xx<-xf,xx,np.nan),color=C1,lw=3.2,label='下の谷（安定）')
ax.plot(np.where(xx>xf,rr,np.nan),np.where(xx>xf,xx,np.nan),color=C4,lw=3.2,label='上の谷（安定）')
ax.plot(np.where(~st,rr,np.nan),np.where(~st,xx,np.nan),color=C2,lw=2.2,ls='--',label='山（不安定）')
ax.plot(rgrid,up,'o',ms=4.5,color=C1,alpha=0.55)
ax.plot(rgrid,dn,'s',ms=4,color=C4,alpha=0.55)
ax.annotate('',xy=(rf,settle(1.0,rf+0.001)-0.03),xytext=(rf,-xf),arrowprops=dict(arrowstyle='-|>',color=C1,lw=2.2,mutation_scale=20))
ax.annotate('',xy=(-rf,settle(-1.0,-rf-0.001)+0.03),xytext=(-rf,xf),arrowprops=dict(arrowstyle='-|>',color=C4,lw=2.2,mutation_scale=20))
ax.text(rf+0.04,-0.15,'行き：r ＝ ＋0.3849 で\n下の谷が消え、上へ跳ぶ',fontsize=11,color=C1)
ax.text(-rf-0.04,0.05,'帰り：r ＝ −0.3849 で\n上の谷が消え、下へ跳ぶ',fontsize=11,color='#1d6b45',ha='right')
ax.plot([rf,-rf],[-xf,xf],'o',ms=10,mfc='white',mec=C3,mew=2.3,zorder=6)
ax.axvspan(-rf,rf,color='#fff3c4',zorder=0)
ax.text(0,-1.62,'この幅では谷が２つ（双安定）',ha='center',fontsize=11,color='#7a5c00')
ax.axvline(0,color=INK,lw=1,ls=':')
ax.plot(0,-1,'o',ms=12,mfc='white',mec=C1,mew=2.6,zorder=7); ax.plot(0,1,'o',ms=12,mfc='white',mec=C4,mew=2.6,zorder=7)
ax.text(0.04,-1.08,'r ＝ ０、上げてきたとき：x ＝ −1',fontsize=10.5,va='top')
ax.text(-0.04,1.08,'r ＝ ０、戻してきたとき：x ＝ ＋1',fontsize=10.5,ha='right')
ax.set_xlim(-1.05,1.05); ax.set_ylim(-1.75,1.6)
ax.set_xlabel('つまみ r',fontsize=12); ax.set_ylabel('止まる場所 x',fontsize=12)
ax.legend(loc='upper left',fontsize=10.5,frameon=False)
ax.set_title('運河のＳ字：r ＝ x³ − x。点は Python で r を上げたとき（丸）と戻したとき（四角）の位置',fontsize=12.5)
fig.tight_layout(); fig.savefig('kw_c02_canal_s.png'); plt.close(fig)

# ---- C03 カスプ：4a^3 + 27b^2 = 0 ----
fig=plt.figure(figsize=(12.5,7.4),dpi=150)
ax=fig.add_axes([0.07,0.1,0.55,0.8]); clean(ax)
a=np.linspace(-2,0,400); b=np.sqrt(-4*a**3/27)
ax.fill_betweenx(a,-b,b,color='#fde2c8',zorder=0)
ax.plot(b,a,color=C2,lw=2.6); ax.plot(-b,a,color=C2,lw=2.6,label='境目：4a³ ＋ 27b² ＝ 0（どの点も折れ目）')
ax.plot(0,0,'o',ms=10,mfc='white',mec=C2,mew=2.4,zorder=5)
ax.annotate('尖った先（カスプ）',xy=(0,0),xytext=(0.35,0.55),fontsize=11.5,color=C2,arrowprops=dict(arrowstyle='->',color=C2))
bw=2/np.sqrt(27); assert abs(bw-0.3849)<1e-4
ax.plot([-1.2,1.2],[-1,-1],color=C1,lw=2,ls='--')
ax.plot([-bw,bw],[-1,-1],'o',ms=9,color=C1,zorder=6)
ax.text(1.22,-1,'a ＝ −1 の線',va='center',fontsize=11,color=C1)
ax.text(0,-1.12,'幅：|b| ＜ 0.3849',ha='center',va='top',fontsize=11.5,color=C1)
ax.text(0,-1.6,'内側：谷が２つ\n（ヒステリシスが起きる）',ha='center',fontsize=11.5,color='#8a4a00')
ax.text(-1.05,0.6,'外側：谷は１つ\n（状態はなめらかに変わる）',ha='center',fontsize=11.5,color='#444444')
ax.set_xlim(-1.5,1.5); ax.set_ylim(-2,1)
ax.set_xlabel('つまみ b（地面の傾き）',fontsize=12); ax.set_ylabel('つまみ a（谷の深さを変える）',fontsize=12)
ax.legend(loc='upper right',fontsize=10,frameon=False)
ax.set_title('カスプの型：V(x) ＝ x⁴/4 ＋ a x²/2 ＋ b x',fontsize=13)
xs=np.linspace(-1.8,1.8,300)
for k,(aa,bb,lab) in enumerate([(-1,0.0,'a ＝ −1, b ＝ ０：内側'),(-1,0.5,'a ＝ −1, b ＝ 0.5：外側'),(1,0.0,'a ＝ ＋1, b ＝ ０：外側')]):
    ax2=fig.add_axes([0.70,0.68-k*0.29,0.27,0.22])
    V=xs**4/4+aa*xs**2/2+bb*xs
    ax2.plot(xs,V,color=INK,lw=2)
    rts=np.roots([1,0,aa,bb]); rts=rts[np.abs(rts.imag)<1e-9].real
    for x0 in rts:
        if 3*x0**2+aa>0: ax2.plot(x0,x0**4/4+aa*x0**2/2+bb*x0,'o',ms=8,color=C1)
    ax2.set_title(lab,fontsize=10.5); ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_ylim(V.min()-0.3,V.min()+2.2)
    for s_ in ax2.spines.values(): s_.set_color('#cccccc')
fig.text(0.835,0.96,'地面の形（青い点が谷の底）',ha='center',fontsize=11.5)
fig.savefig('kw_c03_cusp.png'); plt.close(fig)

# ---- C04 レプリケーター方程式の分水嶺 ----
A=np.array([[3.0,0.0],[1.0,2.0]])
def fdiff(x): f=A@np.array([x,1-x]); return f[0]-f[1]
fig,axs=plt.subplots(1,2,figsize=(13,5.8),dpi=150)
ax=axs[0]; clean(ax)
xg=np.linspace(0,1,300); v=xg*(1-xg)*np.array([fdiff(t) for t in xg])
ax.plot(xg,v,color=INK,lw=2.4); ax.axhline(0,color=GR,lw=1)
ax.fill_between(xg,v,0,where=v<0,color='#dbe9f6'); ax.fill_between(xg,v,0,where=v>0,color='#fbe0dc')
for x0,d in [(0.25,-1),(0.75,1)]:
    ax.annotate('',xy=(x0+0.12*d,0.0),xytext=(x0,0.0),arrowprops=dict(arrowstyle='-|>',color=C2 if d>0 else C1,lw=2.4,mutation_scale=20))
ax.plot([0,1],[0,0],'o',ms=10,color=INK,zorder=5); ax.plot(0.5,0,'o',ms=11,mfc='white',mec=C3,mew=2.5,zorder=6)
ax.annotate('分かれ目 x ＝ 0.5（分水嶺）',xy=(0.5,0),xytext=(0.5,0.17),ha='center',fontsize=11,color='#8a6d00',arrowprops=dict(arrowstyle='->',color=C3))
ax.set_xlabel('仕返しをする国の割合 x',fontsize=12); ax.set_ylabel('割合の動く速さ dx/dt',fontsize=12)
ax.set_title('dx/dt ＝ x(1 − x)(f_する − f_しない)',fontsize=12.5); ax.set_ylim(-0.22,0.22)
ax=axs[1]; clean(ax)
for x0,c in [(0.30,C1),(0.45,C1),(0.55,C2),(0.70,C2)]:
    x=x0; tr=[x]
    for _ in range(1500):
        f=A@np.array([x,1-x]); x=x+0.01*x*(1-x)*(f[0]-f[1]); tr.append(x)
    ax.plot(np.arange(len(tr))*0.01,tr,color=c,lw=2.2); ax.text(-0.3,x0,f'{x0:.2f}',ha='right',va='center',fontsize=10.5,color=c)
ax.axhline(0.5,color=C3,lw=1.6,ls='--'); ax.text(15,0.52,'分かれ目 0.5',ha='right',fontsize=10.5,color='#8a6d00')
ax.set_xlim(-1.6,15); ax.set_ylim(-0.03,1.03)
ax.set_xlabel('時間',fontsize=12); ax.set_ylabel('割合 x',fontsize=12)
ax.set_title('始めの割合が 0.5 のどちら側かで、行き先が決まる',fontsize=12.5)
fig.text(0.5,0.005,'得点の表（数は説明のための架空のもの）：自分が「する」なら相手も「する」で３、「しない」で０。自分が「しない」なら相手が「する」で１、「しない」で２',ha='center',fontsize=10,color='#555555')
fig.tight_layout(rect=(0,0.05,1,1)); fig.savefig('kw_c04_replicator_watershed.png'); plt.close(fig)

# ---- C05 ３つの「戻らない」 ----
fig,axs=plt.subplots(1,3,figsize=(14,5.6),dpi=150)
ax=axs[0]; ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,10)
for (x,y,t) in [(2,7.5,'リスク管理部門\nリスクの指標'),(8,7.5,'経済資本'),(5,3.9,'FP&A部門\n指標を読み戻す')]:
    ax.add_patch(FancyBboxPatch((x-1.6,y-0.9),3.2,1.8,boxstyle='round,pad=0.1',fc='#eef4fb',ec=C1,lw=1.5)); ax.text(x,y,t,ha='center',va='center',fontsize=10)
ax.annotate('',xy=(6.3,7.5),xytext=(3.7,7.5),arrowprops=dict(arrowstyle='-|>',color=C1,lw=2)); ax.text(5,8.1,'× 1.0',ha='center',fontsize=11)
ax.annotate('',xy=(6.4,4.6),xytext=(7.6,6.5),arrowprops=dict(arrowstyle='-|>',color=C2,lw=2)); ax.text(7.4,5.3,'× 0.5',fontsize=11,color=C2)
ax.annotate('',xy=(2.4,6.5),xytext=(3.6,4.7),arrowprops=dict(arrowstyle='-|>',color=C1,lw=2))
ax.text(5,1.9,'一周すると 1.0 × 0.5 ＝ 0.5\n原因：受け渡しの決まりの食い違い\n扱い方：決まりを直せば消える',ha='center',va='top',fontsize=10.5)
ax.set_title('① 一周の点検のずれ（ホロノミー）',fontsize=12.5)
ax=axs[1]; clean(ax)
xx=np.linspace(-1.35,1.35,400); rr=xx**3-xx
ax.plot(np.where(xx<-xf,rr,np.nan),xx,color=C1,lw=2.6); ax.plot(np.where(xx>xf,rr,np.nan),xx,color=C4,lw=2.6)
ax.plot(np.where(np.abs(xx)<=xf,rr,np.nan),xx,color=C2,lw=1.6,ls='--')
ax.annotate('',xy=(rf,1.13),xytext=(rf,-xf),arrowprops=dict(arrowstyle='-|>',color=C1,lw=2))
ax.annotate('',xy=(-rf,-1.13),xytext=(-rf,xf),arrowprops=dict(arrowstyle='-|>',color=C4,lw=2))
ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('条件',fontsize=11); ax.set_ylabel('状態',fontsize=11)
ax.text(0,-1.95,'原因：合理的な判断。どこにも誤りはない\n扱い方：来た道の印を地図に記録する\n強く押し戻せば、元に戻れる',ha='center',va='top',fontsize=10.5)
ax.set_ylim(-1.5,1.5); ax.set_title('② ヒステリシス',fontsize=12.5)
ax=axs[2]; ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,10)
for i,(x,lab) in enumerate([(1.6,'今'),(5,'一度入ると'),(8.4,'出られない')]):
    fc='#fbe0dc' if i==2 else '#f4f4f4'
    ax.add_patch(plt.Circle((x,6.5),1.1,fc=fc,ec=C2 if i==2 else GR,lw=1.6)); ax.text(x,6.5,lab,ha='center',va='center',fontsize=10)
ax.annotate('',xy=(3.8,6.5),xytext=(2.8,6.5),arrowprops=dict(arrowstyle='-|>',color=INK,lw=2))
ax.annotate('',xy=(7.2,6.5),xytext=(6.2,6.5),arrowprops=dict(arrowstyle='-|>',color=INK,lw=2))
ax.text(5,0.3,'例：水に落としたインク、払い戻しのできない予約\n確率の数学では「吸収状態」\n扱い方：決める前に、待つことの値打ちを考える',ha='center',fontsize=10.5)
ax.set_title('③ 不可逆性（一方通行）',fontsize=12.5)
fig.suptitle('３つの「戻らない」：原因が違うので、扱い方も違う',fontsize=14,y=0.99)
fig.tight_layout(rect=(0,0,1,0.95)); fig.savefig('kw_c05_three_kinds.png'); plt.close(fig)
print('ok')
