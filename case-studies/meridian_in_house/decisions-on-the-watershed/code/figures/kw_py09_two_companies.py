"""KW-M17：同じ条件で、来た道の違う２つの会社（Z字に折れた地図）"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fp='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'; fm.fontManager.addfont(fp)
fpb='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
import os
if os.path.exists(fpb): fm.fontManager.addfont(fpb)
plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
BG='#0a1729'; CY='#5fd3f0'; AM='#ffc04d'; VI='#b48cff'; WH='#e8f1fb'

def glow(ax,x,y,z,c,lw=2.2,n=6,alpha=1.0,ls='-',zo=5):
    for k in range(n,0,-1):
        ax.plot(x,y,z,color=c,lw=lw*(1+1.3*k),alpha=0.07*alpha,solid_capstyle='round',zorder=zo)
    ax.plot(x,y,z,color=c,lw=lw,alpha=alpha,ls=ls,solid_capstyle='round',zorder=zo+1)

def dot(ax,x,y,z,c,s=90):
    for k,a in [(9,0.06),(6,0.1),(3.5,0.18)]:
        ax.scatter([x],[y],[z],s=s*k,color=c,alpha=a,depthshade=False,edgecolors='none',zorder=20)
    ax.scatter([x],[y],[z],s=s,color='white',edgecolors=c,linewidths=2.2,depthshade=False,zorder=21)

def setup(ax):
    ax.set_facecolor((0,0,0,0)); ax.set_axis_off()
    ax.set_box_aspect((1.7,1.0,1.25),zoom=1.18); ax.view_init(elev=17,azim=-63)
    ax.set_xlim(-1.12,1.12); ax.set_ylim(0,1); ax.set_zlim(-1.6,1.45)

fig=plt.figure(figsize=(16,9),dpi=120,facecolor=BG)
axL=fig.add_axes([0.0,0.06,0.5,0.80],projection='3d',computed_zorder=False)
axR=fig.add_axes([0.5,0.06,0.5,0.80],projection='3d',computed_zorder=False)
for ax in (axL,axR): setup(ax); ax.patch.set_alpha(0)

Y=np.linspace(0,1,40)
# ---------- left: one gently curved sheet ----------
X=np.linspace(-0.95,0.95,60); XX,YY=np.meshgrid(X,Y); ZZ=0.22*np.sin(2.2*XX)+0.16*np.cos(3*YY)-0.1
axL.plot_surface(XX,YY,ZZ,color=CY,alpha=0.10,linewidth=0,shade=False,zorder=1)
for x0 in np.linspace(-0.95,0.95,13):
    yy=Y; zz=0.22*np.sin(2.2*x0)+0.16*np.cos(3*yy)-0.1; glow(axL,np.full_like(yy,x0),yy,zz,CY,lw=0.8,n=3,alpha=0.7,zo=2)
for y0 in np.linspace(0,1,8):
    xx=X; zz=0.22*np.sin(2.2*xx)+0.16*np.cos(3*y0)-0.1; glow(axL,xx,np.full_like(xx,y0),zz,CY,lw=0.8,n=3,alpha=0.7,zo=2)
yb=0.5; zb=0.16*np.cos(3*yb)-0.1
glow(axL,[0,0],[yb,yb],[-1.5,1.3],CY,lw=1.6,n=7,alpha=0.85,zo=8)
dot(axL,0,yb,zb,CY,s=110)
t=np.linspace(0,2*np.pi,80); axL.plot(0.09*np.cos(t),yb+0.09*np.sin(t),np.full_like(t,zb),color=CY,lw=1.3,alpha=0.8,zorder=22)

# ---------- right: Z-folded sheet  b = p^3 - p ----------
P=np.linspace(-1.3,1.3,240); B=(P**3-P)*1.25  # condition (x)
PP,YY=np.meshgrid(P,Y); BB=(PP**3-PP)*1.25
pc=1/np.sqrt(3); bc=(pc**3-pc)*1.25
def col(p):
    return np.where(p>pc,1,np.where(p<-pc,0,0.5))
# surface colours: upper amber-ish, lower violet-ish, middle grey
from matplotlib.colors import to_rgba
C=np.empty(PP.shape+(4,))
up=PP>pc; lo=PP<-pc; mid=~(up|lo)
C[up]=to_rgba(AM,0.13); C[lo]=to_rgba(VI,0.15); C[mid]=to_rgba('#9fb3c8',0.07)
axR.plot_surface(BB,YY,PP,facecolors=C,linewidth=0,shade=False,zorder=1)
# grid lines along p (ribbons) and along y
for y0 in np.linspace(0,1,8):
    for mask,c,a in [(P>pc,AM,0.75),(P<-pc,VI,0.75),((P>=-pc)&(P<=pc),'#9fb3c8',0.35)]:
        glow(axR,B[mask],np.full(mask.sum(),y0),P[mask],c,lw=0.8,n=3,alpha=a,zo=2)
for p0 in np.concatenate([np.linspace(-1.3,-pc-0.05,6),np.linspace(-pc+0.12,pc-0.12,3),np.linspace(pc+0.05,1.3,6)]):
    c=AM if p0>pc else (VI if p0<-pc else '#9fb3c8'); a=0.7 if abs(p0)>pc else 0.3
    glow(axR,np.full_like(Y,(p0**3-p0)*1.25),Y,np.full_like(Y,p0),c,lw=0.8,n=3,alpha=a,zo=2)
# fold edges
for pe in (pc,-pc):
    be=(pe**3-pe)*1.25; glow(axR,np.full_like(Y,be),Y,np.full_like(Y,pe),WH,lw=1.4,n=5,alpha=0.9,zo=4)
# beam at b=0
yb=0.5
glow(axR,[0,0],[yb,yb],[-1.5,1.3],CY,lw=1.6,n=7,alpha=0.85,zo=8)
# ghost at middle p=0
t=np.linspace(0,2*np.pi,60)
axR.plot(0.07*np.cos(t),np.full_like(t,yb),0.07*np.sin(t)*1.6,color=WH,lw=1.2,ls=(0,(2,2)),alpha=0.8,zorder=22)
axR.text(0.09,yb,0.02,'?',color=WH,fontsize=20,alpha=0.85,zorder=23)
# amber trail: stays on upper layer, comes from the right
pa=np.linspace(1.26,1.0,60); ya=np.linspace(0.2,yb,60)
glow(axR,(pa**3-pa)*1.25,ya,pa,AM,lw=2.4,n=7,zo=10)
# violet trail: starts upper (b~0.3) -> moves left past left fold -> drops -> lower layer back to b=0
p1=np.linspace(1.1,pc,80); y1=np.linspace(0.9,0.75,80); b1=(p1**3-p1)*1.25
glow(axR,b1,y1,p1,VI,lw=2.4,n=7,zo=10)
plow=-2*pc  # lower solution at b=bc (p^3-p = -2/(3*sqrt3))  -> p=-2/sqrt3
assert abs((plow**3-plow)*1.25-bc)<1e-9
glow(axR,[bc,bc],[0.75,0.75],[pc,plow],VI,lw=2.0,n=6,ls=(0,(3,2)),zo=10)
p2=np.linspace(plow,-1.0,60); y2=np.linspace(0.75,yb,60); b2=(p2**3-p2)*1.25
glow(axR,b2,y2,p2,VI,lw=2.4,n=7,zo=10)
assert abs((-1)**3-(-1))<1e-12 and abs(1**3-1)<1e-12
dot(axR,0,yb,1.0,AM,s=110); dot(axR,0,yb,-1.0,VI,s=110)

# ---------- 2D overlay: titles, labels, axis ----------
fig.text(0.25,0.92,'これまでの経営環境多様体：\nいまの位置は描ける',ha='center',va='center',color=WH,fontsize=24,weight='bold',linespacing=1.35)
fig.text(0.75,0.92,'実際には：同じ条件で、\n来た道の違う２つの会社',ha='center',va='center',color='#ffe7b0',fontsize=24,weight='bold',linespacing=1.35)
fig.add_artist(plt.Line2D([0.5,0.5],[0.08,0.96],color='#3b5878',lw=1.2))
for x0 in (0.04,0.54):
    fig.add_artist(plt.Line2D([x0,x0+0.42],[0.10,0.10],color=CY,lw=1.6,alpha=0.85))
    fig.text(x0+0.425,0.10,'▶',color=CY,fontsize=11,va='center',ha='left',alpha=0.85)
    fig.text(x0-0.005,0.10,'為替',color=CY,fontsize=12,va='center',ha='right')

from mpl_toolkits.mplot3d import proj3d
def label3d(ax,x,y,z,txt,c,dx=0,dy=0,fs=15,ha='left',w='normal',box=False):
    fig.canvas.draw()
    X2,Y2,_=proj3d.proj_transform(x,y,z,ax.get_proj())
    disp=ax.transData.transform((X2,Y2)); fx,fy=fig.transFigure.inverted().transform(disp)
    fig.text(fx+dx,fy+dy,txt,color=c,fontsize=fs,ha=ha,va='center',weight=w,zorder=50,bbox=dict(boxstyle='round,pad=0.25',fc=BG,ec='none',alpha=0.75) if box else None)
    return fx,fy
# background radial glow
bg=fig.add_axes([0,0,1,1],zorder=-10); bg.set_axis_off()
gx,gy=np.meshgrid(np.linspace(-1,1,400),np.linspace(-1,1,225))
for cx in (-0.5,0.5):
    pass
R=np.minimum(np.hypot((gx+0.5)*1.0,gy*1.4),np.hypot((gx-0.5)*1.0,gy*1.4))
img=np.zeros(gx.shape+(3,)); base=np.array([10,23,41])/255; hi=np.array([22,48,82])/255
w_=np.clip(1-R/0.9,0,1)**1.6
img=base*(1-w_[...,None])+hi*w_[...,None]
bg.imshow(img,extent=[0,1,0,1],aspect='auto',origin='lower')
label3d(axL,0.06,yb,zb,'同じ条件なら、同じ点',WH,dx=0.012,dy=0.05,fs=15,box=True)
for ax_ in (axL,axR):
    fx,fy=label3d(ax_,0,yb,-1.5,'',CY)
    fig.add_artist(plt.Line2D([fx,fx],[fy,0.10],color=CY,lw=1,ls=(0,(2,3)),alpha=0.5))
    fig.add_artist(plt.Line2D([fx],[0.10],marker='o',ms=8,color=CY,mec='white',mew=1.2))
    fig.text(fx,0.065,'同じ条件',color=CY,fontsize=14,ha='center',va='center')
label3d(axR,-0.05,yb,1.0,'工場は日本',AM,dx=-0.012,dy=0.03,fs=16,ha='right',w='bold',box=True)
label3d(axR,0.05,yb,-1.0,'工場はタイ',VI,dx=0.012,dy=-0.012,fs=16,ha='left',w='bold',box=True)
label3d(axR,b1[0],y1[0],p1[0],'来た道（履歴）',VI,dx=0.01,dy=0.025,fs=14,ha='left',box=True)
label3d(axR,bc,0.0,pc,'折れ目',WH,dx=-0.01,fs=12,ha='right')
label3d(axR,-bc,1.0,-pc,'折れ目',WH,dx=0.01,fs=12,ha='left')
fig.text(0.25,0.815,'１枚の地図。来た道は描かれない',color='#8fb3d1',fontsize=14,ha='center')
fig.text(0.75,0.815,'折れ目のあいだでは、同じ条件の上に地図が２枚重なる',color='#8fb3d1',fontsize=14,ha='center')

fig.savefig('kw_m17_two_companies_same_condition.png',facecolor=BG)
print('fold b',round(bc,4),'lower p at fold',round(plow,4))
