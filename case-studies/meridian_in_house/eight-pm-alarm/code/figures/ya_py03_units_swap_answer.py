# 『夜８時のアラーム』の図 ya_C_units_swap_answer.jpg を描くコード
# 作成：Étale Cohomology　ライセンス：CC BY 4.0
# 日本語は Noto Sans CJK JP のフォントで描く。フォントの場所は、環境に合わせて FB と FR を書き換える
import numpy as np, matplotlib, math
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fb=fm.FontProperties(fname=FB); fr=fm.FontProperties(fname=FR)
BG='#0b1626'; GRID='#24506a'; CY='#5fe3f0'; AM='#ffc35c'; WH='#eafcff'; LINE='#7fd8ea'; GR='#9be7b0'
fig=plt.figure(figsize=(16,9),dpi=168); fig.patch.set_facecolor(BG)
for gx in np.linspace(0,1,33): fig.add_artist(plt.Line2D([gx,gx],[0,1],color='#14304a',lw=0.6,zorder=0))
for gy in np.linspace(0,1,19): fig.add_artist(plt.Line2D([0,1],[gy,gy],color='#14304a',lw=0.6,zorder=0))
def T(x,y,s,size,fp=fb,color=WH,ha='center',va='center'):
    fig.text(x,y,s,fontproperties=fp,fontsize=size,color=color,ha=ha,va=va)
def box(x,y,w,h,ec=LINE,lw=1.6,fc='#10263a'):
    fig.patches.append(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.012',ec=ec,fc=fc,lw=lw,transform=fig.transFigure,zorder=0.5))
box(0.22,0.875,0.56,0.09,lw=2.2,fc='#0f2a40'); T(0.5,0.92,'単位を変えると、答えが入れ替わる',28)
def plotpanel(x0,title,xlab,Qx,dq,near,qoff):
    box(x0,0.08,0.305,0.75)
    T(x0+0.1525,0.79,title,18,color=LINE)
    ax=fig.add_axes([x0+0.04,0.18,0.255,0.58]); ax.set_zorder(3); ax.set_facecolor('#0e2236')
    ax.set_xlim(-0.6,7.2); ax.set_ylim(-0.7,3.9); ax.set_aspect('equal')
    for s in ax.spines.values(): s.set_visible(False)
    for k in range(0,8): ax.axvline(k,color=GRID,lw=0.7,zorder=1)
    for k in range(0,4): ax.axhline(k,color=GRID,lw=0.7,zorder=1)
    ax.axhline(0,color='#5aa7c4',lw=1.6,zorder=2); ax.axvline(0,color='#5aa7c4',lw=1.6,zorder=2)
    ax.set_xticks(range(0,8)); ax.set_yticks(range(0,4))
    ax.tick_params(colors='#a9d7e6',labelsize=11,length=0)
    ax.set_xlabel(xlab,fontproperties=fr,fontsize=13,color='#cdeaf3'); ax.set_ylabel('利益率の差（ポイント）',fontproperties=fr,fontsize=13,color='#cdeaf3')
    P=(0,0); Q=(Qx,0.5); R=(0,3)
    for (A,B,c,lab,off) in [(P,Q,AM,dq,qoff),(P,R,CY,'３',(0.38,0))]:
        for k,a in [(9,0.10),(5,0.18)]: ax.plot([A[0],B[0]],[A[1],B[1]],color=c,lw=k,alpha=a,solid_capstyle='round',zorder=4)
        ax.plot([A[0],B[0]],[A[1],B[1]],color=c,lw=2.6,zorder=5)
        mx,my=(A[0]+B[0])/2+off[0],(A[1]+B[1])/2+off[1]
        ax.text(mx,my,lab,color=c,fontsize=15,fontproperties=fb,ha='center',va='center',zorder=6)
    for (pt,n,o) in [(P,'P',(-0.42,-0.38)),(Q,'Q',(0.15,0.25)),(R,'R',(0.5,-0.05))]:
        ax.plot(*pt,'o',color=WH,ms=8,zorder=7)
        ax.text(pt[0]+o[0],pt[1]+o[1],n,color=WH,fontsize=17,fontproperties=fb,zorder=8)
    tgt=R if near=='R' else Q
    ax.add_patch(Circle(tgt,0.42,fill=False,ec=GR,lw=2.4,zorder=6))
    T(x0+0.1525,0.125,f'いちばん近い：{near}',17,color=GR)
plotpanel(0.025,'月で数える','契約の差（月あたり）',6,'約 6.02','R',(0,0.35))
plotpanel(0.345,'週で数える（１か月＝４週）','契約の差（週あたり）',1.5,'約 1.58','Q',(0.55,-0.6))
# right panel
x0=0.665; box(x0,0.08,0.31,0.75)
T(x0+0.155,0.79,'テンソルの式で書く',18,color=LINE)
fig.text(x0+0.155,0.69,r'距離の２乗 ＝ ',fontproperties=fb,fontsize=19,color=WH,ha='right',va='center')
fig.text(x0+0.155,0.69,r'$g_{ij}\,\Delta x^{i}\,\Delta x^{j}$',fontsize=24,color=WH,ha='left',va='center')
T(x0+0.155,0.625,'同じ添字は、すべての組み合わせを足し合わせる',12.5,fp=fr,color='#a9d7e6')
fig.add_artist(plt.Line2D([x0+0.02,x0+0.29],[0.585,0.585],color='#2f6f8f',lw=1))
T(x0+0.02,0.545,'月で数えるとき',14,ha='left',color=LINE)
fig.text(x0+0.03,0.495,r'$g = \begin{pmatrix}1&0\\0&1\end{pmatrix}$'.replace(r'\begin{pmatrix}1&0\\0&1\end{pmatrix}','\\mathrm{diag}(1,\\,1)'),fontsize=17,color=WH,ha='left',va='center')
fig.text(x0+0.03,0.445,r'$6^2 + 0.5^2 = 36.25,\ \ \sqrt{36.25}\approx 6.02$',fontsize=15,color=AM,ha='left',va='center')
T(x0+0.02,0.385,'週で数えるとき',14,ha='left',color=LINE)
fig.text(x0+0.03,0.335,r'$g = \mathrm{diag}(16,\,1)$',fontsize=17,color=WH,ha='left',va='center')
fig.text(x0+0.03,0.285,r'$16\times 1.5^2 + 0.5^2 = 36.25,\ \ \sqrt{36.25}\approx 6.02$',fontsize=15,color=AM,ha='left',va='center')
box(x0+0.015,0.105,0.28,0.12,ec='#e8c25a',lw=1.6,fc='#1a2430')
T(x0+0.155,0.185,'契約の差の重みを16倍にすると、',14.5,color='#ffe39a')
T(x0+0.155,0.145,'P–Q は約 6.02 に戻る',14.5,color='#ffe39a')
fig.savefig('ya_C_units_swap_answer.png',facecolor=BG)

# PNG を、品質92の JPEG に変換して保存する
from PIL import Image as _Image
_Image.open('ya_C_units_swap_answer.png').convert('RGB').save('ya_C_units_swap_answer.jpg', 'JPEG', quality=92)
