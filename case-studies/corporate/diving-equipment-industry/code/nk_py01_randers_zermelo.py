# 『濁った帰り道』第4章：流れのある経営環境多様体（ランダース型の計量とツェルメロの航行問題）
# 1) 川の例（流れの速さ 0.3）で、流れに乗る時間・逆らう時間・その比を計算する
# 2) 架空の流れ W(x, y) を置いた２次元の地図で、
#    (a) 格子の上でランダース型の計量の長さを足し合わせる最短経路（ダイクストラ法）
#    (b) ツェルメロの舵の向きの式（ポントリャーギンの最大原理から出る式）を撃ち込みで解く方法
#    の２つで、行きと帰りの時間を計算して比べる。地図の上の位置と流れは、すべて架空の数
# 本文の数：1.83／3.44（東南アジア）、3.44／1.91（ヨーロッパ）。差は 0.3％ほど
import numpy as np, heapq
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
def W(x,y): return np.array([0.28+0.06*y, 0.08*np.sin(x)])
def dW(x,y):  # du/dx du/dy dv/dx dv/dy
    return 0.0,0.06,0.08*np.cos(x),0.0
def F(x,y,v):  # Randers norm from Zermelo data, h Euclidean
    w=W(x,y); lam=1-w@w; hv=w@v
    return (np.sqrt(lam*(v@v)+hv*hv)-hv)/lam
P=np.array([0.,0.]); A=np.array([2.2,0.9]); E=np.array([-1.8,1.6])
# (a) grid Dijkstra with Randers edge cost
h=0.02; xs=np.arange(-3,3.4+1e-9,h); ys=np.arange(-1.5,3+1e-9,h)
nx,ny=len(xs),len(ys)
st=[(i,j) for i in range(-4,5) for j in range(-4,5) if (i,j)!=(0,0) and np.gcd(abs(i),abs(j))==1]
def idx(p): return int(round((p[0]-xs[0])/h)), int(round((p[1]-ys[0])/h))
def dij(src,dst):
    s=idx(src); t=idx(dst); D=np.full((nx,ny),np.inf); D[s]=0; pq=[(0,s)]
    while pq:
        d,(i,j)=heapq.heappop(pq)
        if (i,j)==t: return d
        if d>D[i,j]: continue
        for a,b in st:
            I,J=i+a,j+b
            if 0<=I<nx and 0<=J<ny:
                v=np.array([a*h,b*h]); m=((xs[i]+xs[I])/2,(ys[j]+ys[J])/2)
                nd=d+F(m[0],m[1],v)
                if nd<D[I,J]: D[I,J]=nd; heapq.heappush(pq,(nd,(I,J)))
# (b) Pontryagin / Zermelo heading equation, shooting
def rhs(t,s):
    x,y,th=s; u,v=W(x,y); ux,uy,vx,vy=dW(x,y)
    c,sn=np.cos(th),np.sin(th)
    return [c+u, sn+v, sn*sn*vx+sn*c*(ux-vy)-c*c*uy]
def miss(th,src,dst,T=12):
    ev=lambda t,s: (s[0]-src[0])*(dst[0]-src[0])+(s[1]-src[1])*(dst[1]-src[1])-np.dot(dst-src,dst-src)
    ev.terminal=True; ev.direction=1
    r=solve_ivp(rhs,[0,T],[src[0],src[1],th],events=ev,rtol=1e-10,atol=1e-12)
    if r.t_events[0].size==0: return 1e3,None
    p=r.y_events[0][0][:2]; d=dst-src; n=np.array([-d[1],d[0]])/np.linalg.norm(d)
    return (p-src)@n, r.t_events[0][0]
def pont(src,dst):
    d=dst-src; th0=np.arctan2(d[1],d[0])
    g=np.linspace(th0-1.2,th0+1.2,241); vals=[miss(t,src,dst)[0] for t in g]
    for a,b,fa,fb in zip(g[:-1],g[1:],vals[:-1],vals[1:]):
        if fa!=1e3 and fb!=1e3 and fa*fb<0:
            th=brentq(lambda t: miss(t,src,dst)[0],a,b,xtol=1e-12); return miss(th,src,dst)[1],th
res={}
# P：いまの位置、A：東南アジア、E：ヨーロッパ（単位は四半期）
for name,(s,t) in {'P->A':(P,A),'A->P':(A,P),'P->E':(P,E),'E->P':(E,P)}.items():
    g=dij(s,t); p,th=pont(s,t); res[name]=(g,p)
    print(name,'格子のランダース型 %.3f  最適制御 %.3f  差 %.2f%%  流れを考えない距離 %.3f'%(g,p,100*(g-p)/p,np.linalg.norm(t-s)))
xx,yy=np.meshgrid(xs,ys); mag=np.hypot(0.28+0.06*yy,0.08*np.sin(xx)); print('流れの速さ：最大 %.2f、最小 %.2f（どこでも１より小さい）'%(mag.max(),mag.min()))
# 川の例（１次元）
w=0.3
print('川の例：流れに乗る %.2f、逆らう %.2f、比 %.2f'%(1/1.3,1/0.7,1.3/0.7))
# 式 F=(√(λ|v|²+⟨W,v⟩²)−⟨W,v⟩)/λ、λ=1−|W|² に、|v|=1、⟨W,v⟩=±0.3 を入れた値
print('ランダース型の式で：乗る %.2f、逆らう %.2f'%((1-w)/(1-w*w),(1+w)/(1-w*w)))
# 最初の舵の向きと、まっすぐ向かう向きとの差（いまの位置から東南アジアへ）
d=A-P; _,th=pont(P,A); print('最初の舵のずれ（度）: %.1f'%np.degrees(abs(th-np.arctan2(d[1],d[0]))))
