# 第2章：ふつうの VAE と iVAE（Khemakhem たち 2020）で、軸が識別できるかを比べる小さな例
# 答えの分かっている架空の記録２万件（40の時期×500件）。乱数の種を変えて６回ずつ学ばせる
# PyTorch を使う。２つのモデルで12回学ばせるので、CPU では数十分かかる。補助資料02の第2節、補助資料03の第2節
import numpy as np, torch, torch.nn as nn
from scipy.optimize import linear_sum_assignment
torch.set_num_threads(2)
def make_data(seed=0, M=40, n_per=500):
    rng=np.random.default_rng(seed)
    mu=np.zeros((M,2)); sd=np.exp(rng.uniform(np.log(0.2),np.log(3.0),(M,2)))   # 時期ごとに、２つの要因の平均とばらつきが違う
    u=np.repeat(np.arange(M),n_per)
    s=mu[u]+sd[u]*rng.normal(size=(M*n_per,2))                  # 答えの要因（規制の強さ、競争の激しさ）
    W1=rng.normal(size=(2,8)); W2=rng.normal(size=(8,5))
    h=s@W1; h=np.where(h>0,h,0.2*h)                               # 非線形に混ぜる
    x=h@W2+0.05*rng.normal(size=(len(s),5))                      # 観測される５つの指標
    x=(x-x.mean(0))/x.std(0)
    return torch.tensor(x,dtype=torch.float32), torch.tensor(u), s
class Model(nn.Module):
    def __init__(s,ivae,M):
        super().__init__(); s.ivae=ivae; d=5+(M if ivae else 0)
        s.enc=nn.Sequential(nn.Linear(d,64),nn.LeakyReLU(),nn.Linear(64,64),nn.LeakyReLU(),nn.Linear(64,4))
        s.dec=nn.Sequential(nn.Linear(2,64),nn.LeakyReLU(),nn.Linear(64,64),nn.LeakyReLU(),nn.Linear(64,5))
        if ivae: s.pm=nn.Embedding(M,2); s.pv=nn.Embedding(M,2)
        s.M=M
    def forward(s,x,u):
        inp=torch.cat([x,nn.functional.one_hot(u,s.M).float()],1) if s.ivae else x
        h=s.enc(inp); m,lv=h[:,:2],h[:,2:]
        z=m+torch.randn_like(m)*torch.exp(0.5*lv)
        rec=((s.dec(z)-x)**2).sum(1)/(2*0.01)
        if s.ivae: pm,plv=s.pm(u),s.pv(u)
        else: pm,plv=torch.zeros_like(m),torch.zeros_like(m)
        kl=0.5*(plv-lv+(torch.exp(lv)+(m-pm)**2)/torch.exp(plv)-1).sum(1)
        return (rec+kl).mean(), m
def train(x,u,ivae,seed,steps=12000):
    torch.manual_seed(seed); mdl=Model(ivae,int(u.max())+1); opt=torch.optim.Adam(mdl.parameters(),1e-3)
    for t in range(steps):
        idx=torch.randint(0,len(x),(1024,)); loss,_=mdl(x[idx],u[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        torch.manual_seed(999); L=np.mean([mdl(x,u)[0].item() for _ in range(5)]); _,m=mdl(x,u)
    return m.numpy(), L
def mcc(a,b):   # 軸の並び替えを許して、対応する軸どうしの相関（の絶対値）の平均
    C=np.abs(np.corrcoef(a.T,b.T)[:2,2:]); r,c=linear_sum_assignment(-C); return C[r,c].mean()
x,u,s=make_data()
import itertools
for kind in ['VAE','iVAE']:
    R=[train(x,u,kind=='iVAE',seed) for seed in (1,2,3,4,5,6)]
    a=[mcc(z,s) for z,L in R]; Ls=[L for z,L in R]
    best=int(np.argmin(Ls)); top=np.argsort(Ls)[:3]
    b=[mcc(R[i][0],R[j][0]) for i,j in itertools.combinations(top,2)]
    print(kind,'各回の一致',np.round(a,2),'損失',np.round(Ls,1),'| 損失最小の回の一致 %.2f | 損失の小さい３回どうしの一致 平均 %.2f'%(a[best],np.mean(b)),flush=True)
