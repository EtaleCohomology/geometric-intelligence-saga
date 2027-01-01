# 『夜８時のアラーム』の図 ya_C_wedge_exterior.jpg を描くコード
# 作成：Étale Cohomology　ライセンス：CC BY 4.0
# 日本語は Noto Sans CJK JP のフォントで描く。フォントの場所は、環境に合わせて FB と FR を書き換える
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Arc
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fb=fm.FontProperties(fname=FB); fr=fm.FontProperties(fname=FR)
BG='#0b1626'; GRID='#2f6f8f'; CY='#5fe3f0'; AM='#ffc35c'; WH='#eafcff'; LINE='#7fd8ea'; GR='#c9f3c8'; RD='#ff7a7a'
fig=plt.figure(figsize=(16,9),dpi=168); fig.patch.set_facecolor(BG)
for gx in np.linspace(0,1,33): fig.add_artist(plt.Line2D([gx,gx],[0,1],color='#14304a',lw=0.6,zorder=0))
for gy in np.linspace(0,1,19): fig.add_artist(plt.Line2D([0,1],[gy,gy],color='#14304a',lw=0.6,zorder=0))
def T(x,y,s,size,fp=fb,color=WH,ha='center',va='center',**k):
    fig.text(x,y,s,fontproperties=fp,fontsize=size,color=color,ha=ha,va=va,**k)
def M(x,y,s,size,color=WH,ha='center'):
    fig.text(x,y,s,fontsize=size,color=color,ha=ha,va='center',math_fontfamily='dejavusans')
def box(x,y,w,h,ec=LINE,lw=1.6,fc='#10263a'):
    fig.patches.append(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.012',ec=ec,fc=fc,lw=lw,transform=fig.transFigure,zorder=0.5))
box(0.25,0.875,0.50,0.09,lw=2.2,fc='#0f2a40'); T(0.5,0.92,'ウェッジ積と外積代数',28)
# ---------- left panel
box(0.03,0.13,0.315,0.70)
T(0.1875,0.79,'① ウェッジ積の計算',18,color=LINE)
M(0.05,0.725,r'$\alpha = dx,\ \ \beta = dy$',17,ha='left')
M(0.05,0.68,r'$u = (2,\,1),\ \ v = (1,\,3)$',17,ha='left')
T(0.05,0.632,'dx(u) は u の横の成分、dy(u) は縦の成分',11.5,fp=fr,color='#a9d7e6',ha='left')
M(0.05,0.565,r'$(dx\wedge dy)(u,v)$',17,color=CY,ha='left')
M(0.065,0.52,r'$= dx(u)\,dy(v) - dx(v)\,dy(u)$',15,ha='left')
M(0.065,0.475,r'$= 2\times 3 - 1\times 1 = 5$',17,ha='left')
M(0.05,0.395,r'$(dx\wedge dy)(v,u) = 1\times 1 - 2\times 3 = -5$',15,color=AM,ha='left')
T(0.065,0.355,'入れ替えると、符号が逆になる',13,color=AM,ha='left')
M(0.05,0.275,r'$(dx\wedge dy)(u,u) = 2\times 1 - 2\times 1 = 0$',15,color=GR,ha='left')
T(0.065,0.235,'同じ矢印を２本入れると、ゼロになる',13,color=GR,ha='left')
T(0.05,0.165,'一般には (α∧β)(u, v) ＝ α(u)β(v) − α(v)β(u)',12,fp=fr,color='#a9d7e6',ha='left')
# ---------- middle panel
box(0.36,0.13,0.30,0.70)
T(0.51,0.79,'② 向きの付いた面積',18,color=LINE)
ax=fig.add_axes([0.375,0.30,0.27,0.46]); ax.set_zorder(3); ax.set_facecolor('#0e2236')
ax.set_xlim(-0.6,3.6); ax.set_ylim(-0.6,4.4); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_color(LINE)
for k in range(-1,5): ax.axvline(k,color=GRID,lw=0.8); ax.axhline(k,color=GRID,lw=0.8)
ax.axvline(0,color='#5aa7c4',lw=1.5); ax.axhline(0,color='#5aa7c4',lw=1.5)
u=np.array([2,1]); v=np.array([1,3])
ax.add_patch(Polygon([(0,0),tuple(u),tuple(u+v),tuple(v)],closed=True,fc=CY,alpha=0.18,ec=CY,lw=1.2,ls='--'))
def arr(ax,p0,p1,c,lw=3):
    ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle='-|>',mutation_scale=22,lw=lw*2.4,color=c,alpha=0.15,shrinkA=0,shrinkB=0))
    ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle='-|>',mutation_scale=22,lw=lw,color=c,shrinkA=0,shrinkB=0))
arr(ax,(0,0),tuple(u),WH); arr(ax,(0,0),tuple(v),WH)
ax.text(2.1,0.7,'u',color=WH,fontsize=20,fontproperties=fb); ax.text(0.55,3.0,'v',color=WH,fontsize=20,fontproperties=fb)
a1=np.degrees(np.arctan2(1,2)); a2=np.degrees(np.arctan2(3,1))
ax.add_patch(Arc((0,0),2.0,2.0,theta1=a1+4,theta2=a2-6,color=CY,lw=2.4))
t=np.radians(a2-6); ax.add_patch(FancyArrowPatch((1.0*np.cos(t-0.1),1.0*np.sin(t-0.1)),(1.0*np.cos(t),1.0*np.sin(t)),arrowstyle='-|>',mutation_scale=16,color=CY,lw=2))
ax.text(1.55,2.15,'面積 ＋5',color=CY,fontsize=17,fontproperties=fb,ha='center')
T(0.51,0.265,'u から v へ反時計回り：＋5',13.5,color=CY)
T(0.51,0.225,'v から u へ時計回り：−5（向きが逆）',13.5,color=AM)
T(0.51,0.185,'u と u：平行四辺形がつぶれて、面積 0',13.5,color=GR)
# ---------- right panel
box(0.675,0.13,0.295,0.70)
T(0.8225,0.79,'③ 外積代数の作り方',18,color=LINE)
box(0.71,0.62,0.225,0.10,ec=WH,lw=1.6,fc='#14324c'); T(0.8225,0.67,'テンソル代数',19)
box(0.71,0.30,0.225,0.10,ec=CY,lw=1.8,fc='#14324c'); T(0.8225,0.35,'外積代数',19,color=CY)
fig.add_artist(FancyArrowPatch((0.80,0.615),(0.80,0.405),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=22,lw=2.6,color=LINE,zorder=4))
T(0.812,0.545,'割る',15,ha='left',color=WH)
T(0.812,0.505,'「同じものを２回',12.5,fp=fr,ha='left',color='#a9d7e6')
T(0.812,0.47,'掛けたらゼロ」',12.5,fp=fr,ha='left',color='#a9d7e6')
T(0.812,0.433,'α⊗α を 0 とみなす',12.5,fp=fr,ha='left',color='#a9d7e6')
fig.add_artist(FancyArrowPatch((0.725,0.405),(0.725,0.615),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=18,lw=1.8,color='#6b8796',linestyle=(0,(4,3)),zorder=4))
T(0.745,0.51,'×',26,color=RD)
T(0.8225,0.245,'割ったものなので、',13.5,color=RD)
T(0.8225,0.208,'元のテンソル代数は取り戻せない',13.5,color=RD)
T(0.8225,0.16,'実数の上では、反対称なテンソルの集まりと同じとみなせる',10.5,fp=fr,color='#8fb9cb')
fig.savefig('ya_C_wedge_exterior.png',facecolor=BG)

# PNG を、品質92の JPEG に変換して保存する
from PIL import Image as _Image
_Image.open('ya_C_wedge_exterior.png').convert('RGB').save('ya_C_wedge_exterior.jpg', 'JPEG', quality=92)
