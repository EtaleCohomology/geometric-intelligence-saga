# 『濁った帰り道』第6章　均衡の窓：「値引きを待つ客」の小さな理論モデル（数はすべて架空）
# w：正規の値で買わずに、値引きを待つ客の割合
# D：客が予想する「値引きの深さ×信じる度合い」（実効の値引きの深さ）
#    D = d × c。d は過去の値引きの記憶で決まる深さ。c は「値引きはある」と信じる度合い（約束がなければ1）
# 会社が値引きをする確率 p(w) = b + (1-b)/(1+exp(-k(w-w0)))：待つ客が多いほど売れ残り、値引きしやすい
# 待つ損 c_i は N(mu, s^2)。急いで買う客がいるので、待つのは多くても top の割合
# 均衡：w = top × Φ((D p(w) - mu)/s)
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
k,w0,b,mu,s,top=10.0,0.4,0.1,0.10,0.05,0.80
def P(w): return b+(1-b)/(1+np.exp(-k*(w-w0)))
def F(w,D): return top*norm.cdf((D*P(w)-mu)/s)-w
def eqs(D):
    xs=np.linspace(0,1,20001); v=F(xs,D); r=[]
    for i in range(len(xs)-1):
        if v[i]*v[i+1]<0: r.append(brentq(F,xs[i],xs[i+1],args=(D,)))
    return r
def stable(x,D,h=1e-6): return (F(x+h,D)-F(x-h,D))/(2*h)<0
print('実効の値引きの深さ D と、落ち着きどころ（均衡）')
for D in [0.10,0.12,0.15,0.20,0.25,0.30,0.35,0.40]:
    r=eqs(D); print(f' D={D:.2f}: '+', '.join(f'w={x:.2f}{"（安定）" if stable(x,D) else "（不安定）"}' for x in r))
Ds=np.linspace(0.10,0.45,3501); n=[len(eqs(D)) for D in Ds]
for i in range(1,len(Ds)):
    if n[i]!=n[i-1]: print(f' 折れ目：D が {Ds[i-1]:.4f} と {Ds[i]:.4f} の間で、均衡の数が {n[i-1]} から {n[i]} に変わる')
def walk(seq,w):
    out=[]
    for D in seq:
        for _ in range(5000): w=w+0.05*F(w,D)
        out.append(f'D={D:.2f}→w={w:.2f}')
    return out
print('行き（2038 年に向けて値引きを深くする）:',walk([0.10,0.15,0.20,0.25,0.30,0.35],0.0))
print('帰り（値引きの記憶が薄れていく）:',walk([0.35,0.30,0.25,0.20,0.15,0.12,0.10],0.8))
print('2040 年：記憶の深さ d=0.25 のまま、「次の値引きはない」と約束して c を下げる')
for c in [1.0,0.8,0.6,0.5]:
    print(f' c={c:.1f}（D={0.25*c:.3f}）:',walk([0.25*c],0.8)[0])
