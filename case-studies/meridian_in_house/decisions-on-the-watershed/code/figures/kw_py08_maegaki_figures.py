"""まえがきの図（KW-M02, M03, M04, M05, M07, M09）を描く。"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fp='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(fp)
plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
plt.rcParams['axes.unicode_minus']=False
INK='#333333'; C1='#1f6fb2'; C2='#c0392b'; C3='#d4a017'; C4='#2e8b57'; GR='#999999'
def clean(ax):
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.grid(color='#e6e6e6',lw=0.8); ax.set_axisbelow(True)

# ---- M02 正則値定理 ----
fig,axs=plt.subplots(1,2,figsize=(12,6.2),dpi=150)
t=np.linspace(0,2*np.pi,400); ax=axs[0]
ax.plot(np.cos(t),np.sin(t),color=C1,lw=2.5)
for th in np.arange(8)*np.pi/4:
    x,y=np.cos(th),np.sin(th)
    ax.annotate('',xy=(x+0.45*x,y+0.45*y),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=C2,lw=1.8))
ax.text(0,-1.85,'x² ＋ y² ＝ 1（円）\nどの点でも勾配 (2x, 2y) は０でない\n→ なめらかな曲線',ha='center',va='top',fontsize=12)
ax=axs[1]; s=np.linspace(-1.4,1.4,10)
ax.plot([-1.4,1.4],[-1.4,1.4],color=C1,lw=2.5); ax.plot([-1.4,1.4],[1.4,-1.4],color=C1,lw=2.5)
for x in [-1.1,-0.6,0.6,1.1]:
    for y in [x,-x]:
        g=np.array([2*x,-2*y]); g=g/np.linalg.norm(g)*0.4
        ax.annotate('',xy=(x+g[0],y+g[1]),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=C2,lw=1.8))
ax.plot(0,0,'o',ms=11,mfc='white',mec=C2,mew=2.5)
ax.annotate('原点では勾配＝０',xy=(0,-0.08),xytext=(0,-1.2),ha='center',fontsize=11,color=C2,arrowprops=dict(arrowstyle='->',color=C2,lw=1.2))
ax.text(0,-1.85,'x² − y² ＝ 0（２本の直線）\n原点で勾配 (2x, −2y) が０になる\n→ 十字に交差し、なめらかでない',ha='center',va='top',fontsize=12)
for ax in axs:
    ax.set_xlim(-1.9,1.9); ax.set_ylim(-2.9,1.9); ax.set_aspect('equal'); ax.axis('off')
    ax.axhline(0,color='#dddddd',lw=0.8,zorder=0); ax.axvline(0,color='#dddddd',lw=0.8,zorder=0)
fig.suptitle('正則値定理：勾配（赤い矢印）が０にならなければ、図形はなめらか',fontsize=14,y=0.97)
fig.tight_layout(); fig.savefig('kw_m02_regular_value.png'); plt.close(fig)

# ---- M03 超過需要 ----
p=np.linspace(0.6,3.6,600)
def z(p,b): return -(p-1)*(p-2)*(p-3)+b
fig,ax=plt.subplots(figsize=(11,6.5),dpi=150)
cases=[(0,'b ＝ 0（均衡３つ）',C1,'-'),(0.20,'b ＝ 0.20（均衡３つ）',C4,'-'),(0.3849,'b ＝ 0.3849（２つ。うち２つが重なる）',C3,'-'),(0.60,'b ＝ 0.60（均衡１つ）',C2,'-')]
for b,lab,c,ls in cases:
    ax.plot(p,z(p,b),color=c,lw=2.2,label=lab,ls=ls)
    r=np.roots([-1,6,-11,6+b]); r=np.sort(r[np.abs(r.imag)<1e-4].real)
    r=np.unique(np.round(r,3))
    ax.plot(r,np.zeros_like(r),'o',ms=8,mfc='white',mec=c,mew=2.2,zorder=5)
ax.axhline(0,color=INK,lw=1.2)
ax.set_xlabel('りんごの価格 p（みかん１個を１としたとき）',fontsize=12); ax.set_ylabel('りんごの超過需要（買いたい量 − 売りたい量）',fontsize=12)
ax.set_ylim(-1.2,1.6); clean(ax)
ax.legend(fontsize=11,frameon=False,loc='upper right')
ax.set_title('超過需要 ＝ −(p − 1)(p − 2)(p − 3) ＋ b。横軸と交わる点（白丸）が均衡価格',fontsize=13)
ax.text(0.62,-1.12,'数は説明のための架空のもの。b は、取引前の持ち物（初期保有量）が変わって曲線が上下にずれる量',fontsize=9.5,color='#666666')
fig.tight_layout(); fig.savefig('kw_m03_excess_demand.png'); plt.close(fig)

# ---- M04 均衡多様体の断面 ----
pc1,pc2=2-1/np.sqrt(3),2+1/np.sqrt(3); bc=(pc1-1)*(pc1-2)*(pc1-3)
assert abs(bc-0.3849)<1e-4
fig,ax=plt.subplots(figsize=(11,7.5),dpi=150)
P=np.linspace(0.55,3.45,800); B=(P-1)*(P-2)*(P-3)
st=(P<pc1)|(P>pc2)
for mask,ls,lab in [((P<pc1),'-','安定な均衡（少しずれても戻る）'),((P>pc2),'-',None),(((P>=pc1)&(P<=pc2)),':','不安定な均衡（少しずれると離れる）')]:
    ax.plot(B[mask],P[mask],color=C1 if ls=='-' else GR,lw=3 if ls=='-' else 2.4,ls=ls,label=lab)
for bb,pp in [(bc,pc1),(-bc,pc2)]:
    ax.axvline(bb,color=C3,lw=1.2,ls='--'); ax.plot(bb,pp,'o',ms=9,mfc=C3,mec='white',zorder=6)
ax.text(bc+0.02,0.62,'b ＝ 0.3849\n臨界経済',color='#9a7300',fontsize=10.5)
ax.text(-bc-0.02,0.62,'b ＝ −0.3849\n臨界経済',color='#9a7300',fontsize=10.5,ha='right')
# path arrows
hi=lambda b: np.max(np.sort(np.roots([-1,6,-11,6+b])[np.abs(np.roots([-1,6,-11,6+b]).imag)<1e-6].real))
lo=lambda b: np.min(np.sort(np.roots([-1,6,-11,6+b])[np.abs(np.roots([-1,6,-11,6+b]).imag)<1e-6].real))
ax.annotate('',xy=(bc,hi(bc)-0.05),xytext=(bc,pc1+0.04),arrowprops=dict(arrowstyle='-|>',color=C2,lw=2.2,mutation_scale=18))
ax.annotate('',xy=(-bc,lo(-bc)+0.05),xytext=(-bc,pc2-0.04),arrowprops=dict(arrowstyle='-|>',color=C4,lw=2.2,mutation_scale=18))
ax.annotate('',xy=(0.3,lo(0.3)-0.06),xytext=(-0.3,lo(-0.3)-0.06),arrowprops=dict(arrowstyle='-|>',color=C2,lw=1.8))
ax.annotate('',xy=(-0.3,hi(-0.3)+0.06),xytext=(0.3,hi(0.3)+0.06),arrowprops=dict(arrowstyle='-|>',color=C4,lw=1.8))
ax.text(0.0,lo(0)-0.32,'行き：b を大きくする',color=C2,fontsize=11,ha='center')
ax.text(bc+0.03,2.3,'安い均衡が消え、\n高い均衡へ跳ぶ',color=C2,fontsize=10.5)
ax.text(0.0,hi(0)+0.2,'帰り：b を小さくする',color=C4,fontsize=11,ha='center')
ax.text(-bc-0.03,1.75,'高い均衡が消え、\n安い均衡へ跳ぶ',color=C4,fontsize=10.5,ha='right')
ax.set_xlabel('b（取引前の持ち物（初期保有量）の変化を１つの向きで表した量）',fontsize=12)
ax.set_ylabel('りんごの均衡価格 p',fontsize=12)
ax.set_xlim(-1.0,1.0); ax.set_ylim(0.5,3.5); clean(ax)
ax.legend(fontsize=10.5,frameon=False,loc='upper left')
ax.set_title('均衡多様体の１次元の断面：b ＝ (p − 1)(p − 2)(p − 3) を満たす点の集まり',fontsize=13)
fig.text(0.5,0.015,'曲線そのものはどこでもなめらか（多様体）。折れ目に見えるのは、横軸 b の側から見たときだけ。\n'
         '数は説明のための架空の例。安定・不安定は「超過需要が正なら価格が上がる」と仮定したときのもの。',ha='center',fontsize=9.5,color='#555555')
fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig('kw_m04_equilibrium_manifold_slice.png'); plt.close(fig)

# ---- M05 曲面 p^3 - a p - b = 0 ----
from mpl_toolkits.mplot3d import Axes3D  # noqa
fig=plt.figure(figsize=(11,8),dpi=150); ax=fig.add_subplot(111,projection='3d',computed_zorder=False)
a=np.linspace(-1,3,90); pp=np.linspace(-1.6,1.6,120); A,PP=np.meshgrid(a,pp); Bs=PP**3-A*PP
ax.plot_surface(A,Bs,PP,cmap='Blues',alpha=0.7,linewidth=0,rstride=2,cstride=2,vmin=-2.5,vmax=1.8,zorder=1)
aa=np.linspace(0,3,200); bf=2*(aa/3)**1.5; FL=-2.2
for sgn in [1,-1]:
    pf=-sgn*np.sqrt(aa/3)
    assert np.allclose(pf**3-aa*pf, sgn*bf)
    ax.plot(aa,sgn*bf,pf,color=C2,lw=2.4,zorder=5)
    ax.plot(aa,sgn*bf,np.full_like(aa,FL),color=C2,lw=2.4,zorder=5)
ax.set_xlabel('a（条件１）',fontsize=11,labelpad=8); ax.set_ylabel('b（条件２）',fontsize=11,labelpad=8); ax.set_zlabel('p（均衡）',fontsize=11,labelpad=6)
ax.set_zlim(FL,1.8); ax.set_ylim(-6,6); ax.set_xlim(-1,3); ax.view_init(elev=22,azim=-58)
ax.set_title('２つの条件を動かしたときの均衡の集まり：p³ − a·p − b ＝ 0',fontsize=13)
fig.text(0.5,0.03,'曲面はどこでもなめらか。赤い線は、条件の床（a, b）から見たときの折れ目と、その影（4a³ ＝ 27b²）。\n'
         '影の尖った線の内側では均衡が３つ、外側では１つ。説明のための例。',ha='center',fontsize=9.5,color='#555555')
fig.savefig('kw_m05_cusp_surface.png',bbox_inches='tight'); plt.close(fig)

# ---- M07 工場のヒステリシス ----
fig,ax=plt.subplots(figsize=(11,6.2),dpi=150)
ax.plot([125,175],[1,1],color=C1,lw=4,solid_capstyle='round'); ax.plot([95,155],[0,0],color=C2,lw=4,solid_capstyle='round')
ax.axvspan(125,155,color='#fff3c4',zorder=0); ax.text(140,0.5,'125〜155円：落ち着く先が２つ\n（双安定）',ha='center',va='center',fontsize=11,color='#7a5c00')
ax.annotate('',xy=(125,0.06),xytext=(125,0.94),arrowprops=dict(arrowstyle='-|>',color=C2,lw=2,mutation_scale=18))
ax.annotate('',xy=(155,0.94),xytext=(155,0.06),arrowprops=dict(arrowstyle='-|>',color=C1,lw=2,mutation_scale=18))
ax.text(124,0.25,'移転のしきい値\n125円：タイへ移す',ha='right',fontsize=10.5,color=C2)
ax.text(156,0.72,'回帰のしきい値\n155円：日本へ戻す',ha='left',fontsize=10.5,color=C1)
ax.axvline(140,color=GR,lw=1,ls=':'); ax.text(140,1.22,'140円：損得がちょうど同じ',ha='center',fontsize=9.5,color='#666666')
ax.axvline(150,color=INK,lw=1,ls='--')
ax.plot(150,1,'o',ms=11,mfc='white',mec=C1,mew=2.5,zorder=5); ax.plot(150,0,'o',ms=11,mfc='white',mec=C2,mew=2.5,zorder=5)
ax.text(151.5,1.07,'2030年（150円、日本）',fontsize=10.5); ax.text(151.5,-0.13,'2038年（150円、タイ）',fontsize=10.5)
ax.set_yticks([0,1]); ax.set_yticklabels(['タイ','日本'],fontsize=12); ax.set_ylim(-0.35,1.35)
ax.set_xlim(95,175); ax.invert_xaxis()
ax.set_xlabel('為替（１ドル＝○円）　← 円安　　　円高 →',fontsize=12); ax.set_ylabel('工場の場所',fontsize=12)
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.set_title('同じ150円でも、来た道によって工場の場所が違う（数は説明のための架空のもの）',fontsize=13)
fig.tight_layout(); fig.savefig('kw_m07_factory_hysteresis.png'); plt.close(fig)

# ---- M09 フィッシャー計量 ----
def fisher(a,b): return sum((y-x)**2/x for x,y in zip(a,b))
f1=fisher([0.01,0.49,0.50],[0.03,0.47,0.50]); f2=fisher([0.50,0.49,0.01],[0.52,0.47,0.01])
assert abs(f1-0.0408)<1e-3 and abs(f2-0.0016)<1e-4
fig,axs=plt.subplots(1,2,figsize=(12,5.8),dpi=150,gridspec_kw={'width_ratios':[1,1.2]})
ax=axs[0]; ax.bar([0,1],[2,2],color=GR,width=0.5); ax.set_xticks([0,1]); ax.set_xticklabels(['１％ → ３％','50％ → 52％'],fontsize=12)
ax.set_ylim(0,2.8); ax.set_ylabel('割合の差（ポイント）',fontsize=12); clean(ax)
for i in [0,1]: ax.text(i,2.08,'２ポイント',ha='center',fontsize=11)
ax.set_title('ふつうの定規：どちらも同じ長さ',fontsize=12.5)
ax=axs[1]; bars=ax.bar([0,1],[f1,f2],color=[C2,C1],width=0.5); ax.set_xticks([0,1]); ax.set_xticklabels(['Ａ国が１％ → ３％','Ａ国が50％ → 52％'],fontsize=12)
ax.set_ylim(0,0.05); ax.set_ylabel('フィッシャー計量で測った値',fontsize=12); clean(ax)
ax.text(0,f1+0.001,f'約{f1:.3f}',ha='center',fontsize=11); ax.text(1,f2+0.001,f'約{f2:.4f}',ha='center',fontsize=11)
ax.text(0.5,0.032,f'約{f1/f2:.0f}倍',ha='center',fontsize=14,color=C2,weight='bold')
ax.set_title('フィッシャー計量：割合の小さいところの変化を重く数える',fontsize=12.5)
fig.text(0.5,0.01,'どちらもＢ国が49％ → 47％。Ｃ国は変わらない。各国の「変化の２乗 ÷ もとの割合」をすべての国で足した値',ha='center',fontsize=9.5,color='#555555')
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig('kw_m09_fisher_metric.png'); plt.close(fig)
print('ok',round(bc,4),round(f1,4),round(f2,5),round(f1/f2,1))
