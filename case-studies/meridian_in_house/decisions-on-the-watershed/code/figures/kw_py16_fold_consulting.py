import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
plt.rcParams['font.family']='Noto Sans CJK JP'; plt.rcParams['axes.unicode_minus']=False
BG='#0B1630'; CY='#5FD3F3'; GD='#F4C542'; RD='#FF6B6B'; BL='#6FA8FF'; GR='#7CF29A'; TX='#E8F4FF'
fig=plt.figure(figsize=(16,9),dpi=150); fig.patch.set_facecolor(BG)
# --- left: curved map
ax=fig.add_axes([0.0,0.2,0.42,0.7],projection='3d'); ax.computed_zorder=False
ax.set_facecolor(BG)
Z0=-3.0; amin,amax=-1.6,0.8; bm=1.0
P=[(-bm,amin,Z0),(bm,amin,Z0),(bm,amax,Z0),(-bm,amax,Z0)]
ax.add_collection3d(Poly3DCollection([P],facecolor='#132447',edgecolor=CY,alpha=1,lw=1))
x=np.linspace(-0.73,0.73,300)
xs=np.linspace(-np.sqrt(-amin/3),np.sqrt(-amin/3),300)
ax.add_collection3d(Poly3DCollection([list(zip(2*xs**3,-3*xs**2,[Z0]*300))],facecolor='#2E5A8A',edgecolor='none',alpha=1))
for xx,c in ((x[x>0],RD),(x[x<0],BL)): ax.plot(2*xx**3,-3*xx**2,np.full(len(xx),Z0),color=c,lw=3)
X=np.linspace(-1.45,1.45,240); A=np.linspace(amin,amax,180); XX,AA=np.meshgrid(X,A)
BB=-XX**3-AA*XX; ok=np.abs(BB)<=bm; st=(3*XX**2+AA)>0
for m,col,al in ((st&ok,CY,0.55),((~st)&ok,GD,0.55)):
    ax.plot_surface(np.where(m,BB,np.nan),AA,np.where(m,XX,np.nan),color=col,alpha=al,linewidth=0,shade=True,rstride=2,cstride=2)
for xx,c in ((x[x>0],RD),(x[x<0],BL)): ax.plot(2*xx**3,-3*xx**2,xx,color=c,lw=3)
for xv in (0.4,-0.4):
    ax.plot([2*xv**3]*2,[-3*xv**2]*2,[xv,Z0],color=TX,lw=0.8,ls=(0,(3,3)))
ax.set_xlim(-bm,bm); ax.set_ylim(amin,amax); ax.set_zlim(Z0,2.0); ax.set_axis_off()
ax.view_init(elev=22,azim=-78); ax.set_box_aspect((1.2,1.3,1.6))
fig.text(0.21,0.93,'曲がった地図（経営環境多様体）',color=CY,fontsize=17,ha='center')
fig.text(0.21,0.885,'クライアントが置かれた状況を、たくさんの軸で描く',color=TX,fontsize=11.5,ha='center')
fig.text(0.21,0.19,'下の板：曲がった地図を写した影',color=TX,fontsize=11.5,ha='center')
# arrow
fig.text(0.445,0.55,'写す',color=GD,fontsize=16,ha='center')
fig.add_artist(matplotlib.patches.FancyArrowPatch((0.41,0.52),(0.485,0.52),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=30,color=GD,lw=3))
# --- right: flat chart
bx=fig.add_axes([0.52,0.22,0.44,0.64]); bx.set_facecolor('#101E3D')
for s in bx.spines.values(): s.set_color(CY)
bx.tick_params(colors=BG,length=0); bx.set_xticks([]); bx.set_yticks([])
bx.set_xlim(-1.1,1.1); bx.set_ylim(-1.7,0.9)
bx.fill(2*xs**3,-3*xs**2,color='#2E5A8A')
xp=x[x>0]; bx.plot(2*xp**3,-3*xp**2,color=RD,lw=3.5); bx.plot(-2*xp**3,-3*xp**2,color=BL,lw=3.5)
bx.plot([0],[0],marker='*',ms=22,color=GD,mec=TX)
# path crossing (jump)
y0=-1.1; e=2*(-y0/3)**1.5
bx.annotate('',xy=(e,y0),xytext=(-0.95,y0),arrowprops=dict(arrowstyle='-|>',color=TX,lw=2.2))
bx.plot([e],[y0],'o',ms=11,color=RD,mec=TX)
bx.text(e+0.12,y0+0.02,'跳ぶ！',color=RD,fontsize=15,fontweight='bold',va='center')
# path around cusp
t=np.linspace(-0.95,0.95,200); bx.plot(t,0.45-0.25*t**2,color=GR,lw=3,ls=(0,(6,3)))
bx.annotate('',xy=(0.95,0.45-0.25*0.95**2),xytext=(0.85,0.45-0.25*0.85**2),arrowprops=dict(arrowstyle='-|>',color=GR,lw=3))
bx.text(0,0.55,'カスプの先を回り込めば、跳ばずに移れる',color=GR,fontsize=13,ha='center')
bx.text(0.13,0.02,'カスプ',color=GD,fontsize=13)
bx.text(0,-1.38,'影が重なる所',color=TX,fontsize=14,ha='center',fontweight='bold')
bx.text(0,-1.55,'同じ数字でも、違う状態がありうる',color=TX,fontsize=11.5,ha='center')
bx.text(0.62,-0.55,'影の縁＝折れ目\n（注意の線）',color=RD,fontsize=13,ha='left')
bx.set_xlabel('売上',color=TX,fontsize=14); bx.set_ylabel('利益率',color=TX,fontsize=14)
fig.text(0.74,0.93,'平らな図（経営会議の２つの指標）',color=CY,fontsize=17,ha='center')
# --- checklist
fig.text(0.06,0.135,'点検の表（気をつける場所は２種類だけ）',color=GD,fontsize=15)
fig.text(0.06,0.098,'① 影が重なる所（ヒステリシス）：これまでの数字の動き方（時系列で見た軌跡）によって、同じ数字でも違う状態にいることがある',color=TX,fontsize=12)
fig.text(0.08,0.066,'→　数字の時系列の来歴を聞き取る。または、もう１本の指標を見る',color=TX,fontsize=12)
fig.text(0.06,0.028,'② 影の縁（折れ目）の近く：数字が少し動くだけで、状態が別の場所へ跳ぶ　→　跳ぶ構えをする',color=TX,fontsize=12)
plt.savefig('kw_fold_cusp_consulting.png',facecolor=BG)
