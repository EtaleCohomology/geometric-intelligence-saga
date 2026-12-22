import io
import numpy as np, matplotlib, warnings
warnings.filterwarnings('ignore')
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Ellipse, Circle, Polygon as MPoly
import geopandas as gpd
from pyproj import Geod
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f] or [f for f in fm.findSystemFonts() if 'NotoSansCJK' in f]
fm.fontManager.addfont(fp[0]); plt.rcParams['font.family']=fm.FontProperties(fname=fp[0]).get_name()
BG='#dfe3e8'; T='#1b2a3a'; D='#5b6b7a'; OR='#e0661b'; BL='#2f6fd6'; LAND='#c3cbb8'; SEA='#eef2f5'; G='#0a7fa8'
merc=lambda lat: np.degrees(np.log(np.tan(np.pi/4+np.radians(lat)/2)))
world=gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
def draw_land(ax):
    for geom in world.geometry:
        polys=[geom] if geom.geom_type=='Polygon' else list(geom.geoms)
        for p in polys:
            x,y=np.array(p.exterior.coords).T
            if y.min()<-60: continue
            for sh in (0,360):
                ax.add_patch(MPoly(np.c_[x+sh,merc(np.clip(y,-80,80))],closed=True,fc=LAND,ec='#9aa58f',lw=0.6))
A=(139.64,35.44); B=(-122.42+360,37.77)
g=Geod(ellps='sphere')
gc=np.array(g.npts(A[0],A[1],B[0]-360,B[1],300)); gc=np.vstack([[A[0],A[1]],gc,[B[0],B[1]]]); gc[:,0]=np.where(gc[:,0]<0,gc[:,0]+360,gc[:,0])
def mapax(ax,lon0,lon1,lat0,lat1):
    ax.set_facecolor(SEA); draw_land(ax); ax.set_xlim(lon0,lon1); ax.set_ylim(merc(lat0),merc(lat1)); ax.set_xticks([]); ax.set_yticks([])
    for lat in range(-10,71,10): ax.axhline(merc(lat),color='white',lw=0.8)
    for lon in range(120,261,10): ax.axvline(lon,color='white',lw=0.8)
    for sp in ax.spines.values(): sp.set_edgecolor(D)
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
fig.text(0.5,0.945,'海図の上でまっすぐな線と、いちばん短い道',ha='center',color=T,fontsize=30,fontweight='bold')
fig.text(0.5,0.895,'リン「地図の描き方によって、まっすぐに見える道が変わる、ということですね」',ha='center',color=D,fontsize=18)
# Panel 1: Mercator
a=fig.add_axes([0.03,0.10,0.58,0.74]); mapax(a,125,250,-5,66)
a.plot([A[0],B[0]],[merc(A[1]),merc(B[1])],color=OR,lw=4)
a.plot(gc[:,0],merc(gc[:,1]),color=BL,lw=4)
for (x,y),n,ha in [(A,'横浜','right'),(B,'サンフランシスコ','left')]:
    a.plot(x,merc(y),'o',ms=12,color=T); a.text(x+(-2 if ha=='right' else -1),merc(y)-4,n,ha=ha if n=='横浜' else 'right',va='top',color=T,fontsize=20)
a.text(166,merc(33.5),'海図の上でまっすぐな線\n（羅針盤の向きが一定）\n約8,750 km',ha='center',va='top',color=OR,fontsize=19)
a.text(188,merc(52),'大円の一部（いちばん短い道）\n約8,290 km',ha='center',va='bottom',color=BL,fontsize=19)
a.text(127,merc(-3),'メルカトル図法の海図（角度が正しく写る）',color=T,fontsize=17,va='bottom')
# Panel 2: globe, great circle
b=fig.add_axes([0.64,0.47,0.34,0.38]); b.set_facecolor(BG); b.set_aspect('equal'); b.axis('off'); b.set_xlim(-1.6,1.6); b.set_ylim(-1.15,1.15)
b.add_patch(Circle((0,0),1,fc='#cfe0ea',ec=D,lw=1.5))
b.add_patch(Ellipse((0,0),2,0.55,angle=0,fill=False,ec=D,lw=1,ls=(0,(3,3))))
ang=25; b.add_patch(Ellipse((0,0),2,0.9,angle=ang,fc=BL,alpha=0.18,ec=BL,lw=3))
b.plot(0,0,'o',ms=9,color=T); b.text(0.05,-0.12,'地球の中心',color=T,fontsize=15,va='top')
t=np.radians([150,40]); 
for th in t:
    x=np.cos(th); y=0.45*np.sin(th); r=np.radians(ang); X,Y=x*np.cos(r)-y*np.sin(r),x*np.sin(r)+y*np.cos(r)
    b.plot(X,Y,'o',ms=10,color=T)
b.text(0,1.08,'大円：地球の中心を通る平面で切った、切り口の円',ha='center',va='bottom',color=T,fontsize=15.5)
# Panel 3: chain of short straight lines
c=fig.add_axes([0.64,0.10,0.34,0.30]); mapax(c,125,250,15,62)
c.plot(gc[:,0],merc(gc[:,1]),color=BL,lw=2,ls=(0,(4,3)))
idx=np.linspace(0,len(gc)-1,8).astype(int); W=gc[idx]
c.plot(W[:,0],merc(W[:,1]),color=G,lw=3.5,marker='o',ms=7)
c.set_title('大円の道を、短いまっすぐな線でつないで進む',color=T,fontsize=15.5,pad=6)
fig.text(0.81,0.045,'（地球を球として計算した値）',ha='center',color=D,fontsize=13)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('tw_SEC14_mercator_great_circle.jpg',quality=95)
