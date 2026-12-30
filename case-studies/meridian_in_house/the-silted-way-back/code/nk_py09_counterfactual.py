# 『濁った帰り道』第10章・第11章：２つの「もし、あのとき」と、ストリング図の小さな例（数はすべて架空）
import numpy as np, datetime as dt
from scipy.stats import binom
# (1) もし 2038 年に値引きをしていなかったら：2039 年度の正規の価格での販売台数は、実際より何％多かったか
#     2039 年度＝値引きをやめた四半期から数えて３〜６四半期目。一時的な影響 A（％）、半分になるまでの四半期 hl、恒久的な影響 B（％）
#     推定の幅（中央・低い側・高い側）と、因果グラフの２つの形を入れた幅
def lost(A,B,hl): return np.mean([A*0.5**(t/hl)+B for t in [3,4,5,6]])
for lab,(A,B,hl) in {'低い側':(10,10.2,1),'中央':(14,11.4,2),'高い側':(20,12.7,3)}.items():
    v=lost(A,B,hl); print('%s：実際の販売は値引きをしなかった場合より %.1f％少ない → 値引きをしなかったら %.0f％多かった'%(lab,v,100*v/(100-v)))
# (2) もし本社が 2039 年 11 月から、客の同意を得た記録を直接見ていたら
#     2039 年３月のロットの客のうち、記録を共有する人の割合 r を 8〜12％とする
#     冷たい水での潜水の記録が週ごとに増え、ずれた記録の割合が偶然（１％）とは言えなくなった週から、取り寄せて確認するまで２週間
start=dt.date(2039,11,1); base=dt.date(2040,1,29)   # base：本社の月報に最初の知らせが載った日
weeks=np.arange(0,20); N=60+25*weeks; p_bad=0.15; p0=0.01
def detect(r,seed):
    rng=np.random.default_rng(seed); cn=ck=0
    for w in weeks:
        n=rng.binomial(N[w],r); k=rng.binomial(n,p_bad); cn+=n; ck+=k
        if ck>=8 and binom.sf(ck-1,cn,p0)<1e-3: return start+dt.timedelta(weeks=int(w)+1+2)
allv=[]
for r in [0.08,0.10,0.12]:
    lead=[(base-detect(r,s)).days/7 for s in range(1000)]; allv+=lead
    print('共有する割合 %d％：何週早いか（10％点・中央・90％点）'%round(100*r),np.percentile(lead,[10,50,90]).round(1))
print('３つを合わせると：',np.percentile(allv,[10,50,90]).round(1),'週')
# (3) ストリング図の小さな例：季節 S が、値引き D と売れ行き Y の両方に影響する
pS={0:0.5,1:0.5}                       # 1：ダイビングの季節
pD={0:0.8,1:0.2}                       # P(D=1|S)：季節には値引きをしにくい
pY={(0,0):0.3,(0,1):0.4,(1,0):0.7,(1,1):0.8}   # P(Y=1|S,D)：値引きは売れ行きを 0.10 上げる
def obs(d):
    num=sum(pS[s]*(pD[s] if d else 1-pD[s])*pY[(s,d)] for s in pS); den=sum(pS[s]*(pD[s] if d else 1-pD[s]) for s in pS); return num/den
def do(d): return sum(pS[s]*pY[(s,d)] for s in pS)   # 値引きの箱に入る線を切って、値引きを外から決める
print('観察したデータ：値引きをした %.2f ／しなかった %.2f、差 %+.2f'%(obs(1),obs(0),obs(1)-obs(0)))
print('線を切って計算：値引きをした %.2f ／しなかった %.2f、差 %+.2f'%(do(1),do(0),do(1)-do(0)))
