# 『夜８時のアラーム』の図 ya_C_tensor_coordinates.jpg を描くコード
# 作成：Étale Cohomology　ライセンス：CC BY 4.0
# 日本語は Noto Sans CJK JP のフォントで描く。フォントの場所は、環境に合わせて FB と FR を書き換える
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fb=fm.FontProperties(fname=FB); fr=fm.FontProperties(fname=FR)
BG='#0b1626'; GRID='#2f6f8f'; CY='#5fe3f0'; AM='#ffc35c'; WH='#eafcff'; LINE='#7fd8ea'
fig=plt.figure(figsize=(16,9),dpi=168); fig.patch.set_facecolor(BG)
def T(x,y,s,size,fp=fb,color=WH,ha='center',va='center',ax=None,**k):
    (ax or fig).text(x,y,s,fontproperties=fp,fontsize=size,color=color,ha=ha,va=va,**k)
def box(x,y,w,h,ec=LINE,lw=1.6,fc='#10263a',alpha=0.9,ax=None):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.012',ec=ec,fc=fc,lw=lw,alpha=alpha,transform=fig.transFigure)
    fig.patches.append(p)
# background faint grid
for gx in np.linspace(0,1,33): fig.add_artist(plt.Line2D([gx,gx],[0,1],color='#14304a',lw=0.6,zorder=0))
for gy in np.linspace(0,1,19): fig.add_artist(plt.Line2D([0,1],[gy,gy],color='#14304a',lw=0.6,zorder=0))
# title
box(0.17,0.875,0.66,0.09,lw=2.2,fc='#0f2a40')
T(0.5,0.92,'座標を取り替えると、成分は決まった規則で変わる',27)
u=np.array([1,2]); v=np.array([2,-1]); w=u+v
Pi=np.array([[1,0],[-1,1]])
def glowline(ax,xs,ys,c,lw,ls='-',z=3):
    for k,a in [(lw*4,0.08),(lw*2.2,0.15)]: ax.plot(xs,ys,color=c,lw=k,alpha=a,ls=ls,solid_capstyle='round',zorder=z)
    ax.plot(xs,ys,color=c,lw=lw,ls=ls,solid_capstyle='round',zorder=z+1)
def arrow(ax,p0,p1,c,lw=3.2,ls='-'):
    for k,a in [(lw*3.5,0.10),(lw*2,0.18)]:
        ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle='-|>',mutation_scale=24,lw=k,color=c,alpha=a,shrinkA=0,shrinkB=0,linestyle=ls,zorder=5))
    ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle='-|>',mutation_scale=24,lw=lw,color=c,shrinkA=0,shrinkB=0,linestyle=ls,zorder=6))
def panel(rect,skew,title):
    ax=fig.add_axes(rect); ax.set_facecolor('#0e2236')
    ax.set_xlim(-1.3,4.3); ax.set_ylim(-2.3,3.3); ax.set_aspect('equal')
    for s in ax.spines.values(): s.set_color(LINE); s.set_linewidth(1.6)
    ax.set_xticks([]); ax.set_yticks([])
    if not skew:
        for k in range(-2,6): ax.axvline(k,color=GRID,lw=0.9,zorder=1); ax.axhline(k,color=GRID,lw=0.9,zorder=1)
        ax.axvline(0,color='#5aa7c4',lw=1.6,zorder=2); ax.axhline(0,color='#5aa7c4',lw=1.6,zorder=2)
        e1,e2=np.array([1,0]),np.array([0,1]); n1,n2=r'$e_1$',r'$e_2$'
    else:
        xs=np.array([-3,6])
        for k in range(-2,6): ax.axvline(k,color=GRID,lw=0.9,zorder=1)
        for b in range(-8,6): ax.plot(xs,xs+b,color=GRID,lw=0.9,zorder=1)
        ax.axvline(0,color='#5aa7c4',lw=1.6,zorder=2); ax.plot(xs,xs,color='#5aa7c4',lw=1.6,zorder=2)
        e1,e2=np.array([1,1]),np.array([0,1]); n1,n2=r"$e_1'$",r"$e_2'$"
    # basis
    for e,n,off in [(e1,n1,(0.12,-0.28)),(e2,n2,(-0.42,0.05))]:
        ax.add_patch(FancyArrowPatch((0,0),tuple(e),arrowstyle='-|>',mutation_scale=16,lw=2.6,color='#9be7b0',zorder=7,shrinkA=0,shrinkB=0))
        ax.text(e[0]+off[0],e[1]+off[1],n,color='#9be7b0',fontsize=19,zorder=8)
    # parallelogram helper
    glowline(ax,[u[0],w[0]],[u[1],w[1]],AM,1.6,ls=(0,(4,3)))
    arrow(ax,(0,0),tuple(u),CY); arrow(ax,(0,0),tuple(v),AM); arrow(ax,(0,0),tuple(w),WH,lw=3.6)
    ax.text(u[0]-0.55,u[1]+0.05,'u',color=CY,fontsize=20,fontproperties=fb,zorder=9)
    ax.text(v[0]+0.12,v[1]-0.35,'v',color=AM,fontsize=20,fontproperties=fb,zorder=9)
    ax.text(w[0]+0.15,w[1]+0.08,'w',color=WH,fontsize=20,fontproperties=fb,zorder=9)
    ax.plot(0,0,'o',color=WH,ms=5,zorder=9)
    return ax
L=[0.055,0.33,0.30,0.47]; R=[0.645,0.33,0.30,0.47]
panel(L,False,''); panel(R,True,'')
T(0.205,0.83,'座標１（直交する格子）',18,color=LINE)
T(0.795,0.83,'座標２（斜めの格子）',18,color=LINE)
# component boxes
def comp(x,lines):
    box(x,0.148,0.30,0.165,lw=1.4,fc='#0f2638')
    for i,(s,c) in enumerate(lines):
        T(x+0.015,0.288-i*0.037,s,15,ha='left',color=c,fp=fr if i==3 else fb)
comp(0.055,[('u ＝ (1, 2)',CY),('v ＝ (2, −1)',AM),('w ＝ (3, 1)',WH),('w ＝ u ＋ v ： 3 ＝ 1 ＋ 2、1 ＝ 2 ＋ (−1)','#c9f3c8')])
comp(0.645,[('u ＝ (1, 1)',CY),('v ＝ (2, −3)',AM),('w ＝ (3, −2)',WH),('w ＝ u ＋ v ： 3 ＝ 1 ＋ 2、−2 ＝ 1 ＋ (−3)','#c9f3c8')])
# middle rule
box(0.37,0.43,0.26,0.26,lw=1.8,fc='#11304a')
T(0.5,0.655,'成分の変わり方の規則',17,color=LINE)
T(0.5,0.595,'座標１の成分 (a, b) → 座標２の成分 (a′, b′)',12.5,fp=fr,color='#a9d7e6')
T(0.5,0.535,'a′ ＝ a',20,color=WH)
T(0.5,0.475,'b′ ＝ −a ＋ b',20,color=WH)
for xa,xb in [(0.358,0.37),(0.63,0.642)]:
    fig.add_artist(FancyArrowPatch((xa,0.56),(xb,0.56),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=18,lw=2.2,color=LINE))
T(0.5,0.395,'u、v、w のどれにも、同じ規則',13,fp=fr,color='#a9d7e6')
# bottom band
box(0.08,0.035,0.84,0.095,ec='#e8c25a',lw=1.8,fc='#1a2430')
T(0.5,0.098,'矢印そのものは変わらない。変わるのは成分だけ。',17)
T(0.5,0.058,'両辺の成分が同じ規則で変わるから、等式 w ＝ u ＋ v は、どの座標で見ても成り立つ',15.5,color='#ffe39a')
T(0.985,0.012,'平面全体で同じ規則になる座標の取り替えの場合。ベクトルは、１階の反変テンソルの例',11,fp=fr,color='#8fb9cb',ha='right')
fig.savefig('ya_C_tensor_coordinates.png',facecolor=BG)

# PNG を、品質92の JPEG に変換して保存する
from PIL import Image as _Image
_Image.open('ya_C_tensor_coordinates.png').convert('RGB').save('ya_C_tensor_coordinates.jpg', 'JPEG', quality=92)
