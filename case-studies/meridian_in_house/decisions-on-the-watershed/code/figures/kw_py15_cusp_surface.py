import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
plt.rcParams['font.family']='Noto Sans CJK JP'; plt.rcParams['axes.unicode_minus']=False
fig=plt.figure(figsize=(11,9),dpi=170); ax=fig.add_subplot(111,projection='3d'); ax.computed_zorder=False
Z0=-3.0; amin,amax=-1.6,0.8; bm=1.0
X=np.linspace(-1.45,1.45,300); A=np.linspace(amin,amax,220); XX,AA=np.meshgrid(X,A)
BB=-XX**3-AA*XX; ok=np.abs(BB)<=bm
st=(3*XX**2+AA)>0
x=np.linspace(-0.73,0.73,300)
P=[(-bm,amin,Z0),(bm,amin,Z0),(bm,amax,Z0),(-bm,amax,Z0)]
ax.add_collection3d(Poly3DCollection([P],facecolor='#EFE6D2',edgecolor='#9C7A48',alpha=1))
xs=np.linspace(-np.sqrt(-amin/3),np.sqrt(-amin/3),300)
poly=list(zip(2*xs**3,-3*xs**2,[Z0]*300))
ax.add_collection3d(Poly3DCollection([poly],facecolor='#8E9AAF',edgecolor='none',alpha=1))
for xx in (x[x>0],x[x<0]):
    ax.plot(2*xx**3,-3*xx**2,np.full(len(xx),Z0),color='#C0392B' if xx[0]>0 else '#2471A3',lw=3)
for mask,col,al in ((st,'#7FB3D5',0.92),(~st,'#F0B27A',0.95)):
    m=mask&ok
    ax.plot_surface(np.where(m,BB,np.nan),AA,np.where(m,XX,np.nan),color=col,alpha=al,linewidth=0,shade=True,rstride=2,cstride=2)
x=np.linspace(-0.73,0.73,300); a=-3*x**2; b=2*x**3
for sgn,c in ((1,'#C0392B'),(-1,'#2471A3')):
    mm=(np.sign(x)==sgn)
    ax.plot(b[mm],a[mm],x[mm],color=c,lw=3.2,zorder=20)
for xv in (0.35,0.6,-0.35,-0.6):
    av,bv=-3*xv**2,2*xv**3; ax.plot([bv,bv],[av,av],[xv,Z0],color='#444',lw=1,ls=(0,(4,3)))
for bv,av in ((-0.6,0.5),(0.6,0.5),(0,-0.3)):
    ax.quiver(bv,av,2.8,0,0,-0.7,color='#D4AC0D',lw=2.2,arrow_length_ratio=0.3)
ax.set_xlim(-bm,bm); ax.set_ylim(amin,amax); ax.set_zlim(Z0,2.2)
ax.set_axis_off(); ax.view_init(elev=22,azim=-78); ax.set_box_aspect((1.2,1.3,1.6))
fig.canvas.draw()
def P2(x,y,z):
    X2,Y2,_=proj3d.proj_transform(x,y,z,ax.get_proj()); return fig.transFigure.inverted().transform(ax.transData.transform((X2,Y2)))
def lab(txt,pt,dx,dy,c='#1F2E4A',ha='left'):
    p=P2(*pt); fig.text(p[0]+dx,p[1]+dy,txt,fontsize=13,color=c,ha=ha,va='center',bbox=dict(boxstyle='round,pad=0.25',fc='white',ec=c,lw=0.8))
    fig.add_artist(matplotlib.lines.Line2D([p[0],p[0]+dx*0.85],[p[1],p[1]+dy*0.85],transform=fig.transFigure,color=c,lw=1))
    fig.add_artist(matplotlib.lines.Line2D([p[0]],[p[1]],marker='o',ms=4,transform=fig.transFigure,color=c))
lab('真上からの光',(0.6,0.5,2.1),0.06,0.0,'#9A7D0A')
lab('カスプ（尖った先）',(0,0,Z0),0.10,0.06)
lab('影の縁＝折れ目',(2*0.55**3,-3*0.55**2,Z0),0.12,-0.02,'#C0392B')
lab('曲面が折り重なる所',(0.05,-0.9,0.0),-0.30,0.14,ha='right')
lab('影が重なる所（止まれる所が２つ）',(0,-1.2,Z0),-0.22,-0.07,ha='right')
lab('つまみの平面',(-0.9,0.6,Z0),-0.12,0.05,ha='right')
fig.text(0.5,0.04,'曲面の高さ：つまみ a と b の値ごとの、ボールが止まれる位置\n青い面：谷の底　　橙の面：山の頂上（谷と谷の間）　　赤と青の線：曲面が折り返す所とその影',ha='center',fontsize=11.5,color='#1F2E4A',linespacing=1.6)
plt.savefig('kw_cusp_surface_shadow.png',facecolor='white')
