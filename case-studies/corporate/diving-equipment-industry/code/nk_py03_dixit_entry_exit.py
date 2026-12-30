# 『濁った帰り道』第5章：オーストラリアに、もう一度入るか（ディキシットの参入と撤退、1989 年）
# 売上総利益 P（億円／年）は、揺れの大きさ σ の幾何ブラウン運動に従う（平均の伸びは０とする）
# 固定費 w=3.0、もう一度入る費用 k=6.0、出る費用 l=1.5、利子 r=5％（数はすべて架空）
# 入っていない会社の価値 V0=A P^β1、入っている会社の価値 V1=B P^β2 + P/(r−μ) − w/r
# 入る境目 H：V0(H)=V1(H)−k（価値の一致）と V0'(H)=V1'(H)（滑らかな接続）
# 出る境目 L：V1(L)=V0(L)−l と V1'(L)=V0'(L)
import numpy as np
from scipy.optimize import fsolve
def roots(mu,s,r):
    a=0.5*s*s; b=mu-a; c=-r; d=np.sqrt(b*b-4*a*c); return (-b+d)/(2*a),(-b-d)/(2*a)
def dixit(w,k,l,r,mu,s):
    b1,b2=roots(mu,s,r)
    def eq(x):
        A,B,H,L=x
        V0=lambda P:A*P**b1; d0=lambda P:A*b1*P**(b1-1)
        V1=lambda P:B*P**b2+P/(r-mu)-w/r; d1=lambda P:B*b2*P**(b2-1)+1/(r-mu)
        return [V0(H)-(V1(H)-k), d0(H)-d1(H), V1(L)-(V0(L)-l), d1(L)-d0(L)]
    for g in [(0.5,5,w*1.5,w*0.6),(1,10,w*2,w*0.5),(0.1,1,w*1.3,w*0.8)]:
        sol,info,ier,msg=fsolve(eq,g,full_output=True)
        if ier==1 and sol[2]>sol[3]>0: return sol[2],sol[3]
w,k,l,r,mu=3.0,6.0,1.5,0.05,0.0
print('将来が変わらない場合：入る境目 %.2f 億円、出る境目 %.3f 億円'%(w+r*k,w-r*l))
with np.errstate(all='ignore'):
    for s in [0.10,0.20,0.30]:
        H,L=dixit(w,k,l,r,mu,s); print('揺れ %d％：入る境目 %.2f 億円、出る境目 %.2f 億円'%(round(100*s),H,L))
    H,L=dixit(w,k,l,r,mu,0.20)
print('いまの 3.8 億円は、出る境目 %.2f と入る境目 %.2f の間にある：%s'%(L,H,L<3.8<H))
