# 第3章：因果フォレストで、地図の場所ごとの施策の影響の違いを推定する
# 二重機械学習（Chernozhukov たち 2018）で交絡を除き、因果フォレスト（Wager & Athey 2018; Athey, Tibshirani & Wager 2019）で推定する
# EconML 0.17.1 の CausalForestDML を使う。補助資料02の第4節、補助資料03の第3節
import numpy as np
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
rng=np.random.default_rng(11)
n=8000
z=rng.uniform(-2,2,(n,2))                       # 地図の上の会社の位置（２つの座標）
tau=1.0+2.0/(1+np.exp(-2.5*z[:,0]))             # 実際の施策の影響：左端で約１、右端で約３
p=1/(1+np.exp(-(1.5*z[:,1]+0.5*z[:,0])))        # 施策をする確率：上の会社ほど施策をしやすい（交絡）
p=np.clip(p,0.02,0.98)
T=(rng.random(n)<p).astype(int)
base=1.5*z[:,1]+np.sin(z[:,0])                  # 施策をしなくても、上の会社ほど業績がよい
Y=base+tau*T+rng.normal(size=n)
import warnings; warnings.filterwarnings('ignore')
cf=CausalForestDML(model_y=RandomForestRegressor(min_samples_leaf=20,random_state=0),
                   model_t=RandomForestClassifier(min_samples_leaf=20,random_state=0),
                   discrete_treatment=True,n_estimators=1000,min_samples_leaf=10,random_state=0,cv=3)
cf.fit(Y,T,X=z)
# 地図を格子に区切って、場所ごとの推定と 95% の信頼区間
g=np.linspace(-1.8,1.8,7); G=np.array([[a,b] for b in g[::-1] for a in g])
est=cf.effect(G); lo,hi=cf.effect_interval(G,alpha=0.05); w=hi-lo
truth=1.0+2.0/(1+np.exp(-2.5*G[:,0]))
print('素朴な比較（施策をした会社とない会社の平均の差）: %.2f   実際の平均の影響: %.2f'%(Y[T==1].mean()-Y[T==0].mean(), tau.mean()))
print('左端と右端の推定（真ん中の高さ）: 左 %.2f（実際 %.2f）  右 %.2f（実際 %.2f）'%(cf.effect(np.array([[-1.8,0]]))[0],1+2/(1+np.exp(4.5)),cf.effect(np.array([[1.8,0]]))[0],1+2/(1+np.exp(-4.5))))
cover=np.mean((lo<=truth)&(truth<=hi))
print('49 の場所のうち、信頼区間が実際の値を含んだ割合: %.2f'%cover)
print('信頼区間の幅：地図の真ん中の高さ %.2f  上の端 %.2f  下の端 %.2f'%(w[(np.abs(G[:,1])<0.1)].mean(), w[G[:,1]>1.7].mean(), w[G[:,1]<-1.7].mean()))
print('施策をした会社の割合：上の端 %.2f  下の端 %.2f'%(T[z[:,1]>1.5].mean(), T[z[:,1]<-1.5].mean()))
mid=w[(np.abs(G[:,1])<0.1)].mean()
wh=w>1.5*mid
print('幅が真ん中の高さの平均の1.5倍を超える場所: %d / 49'%wh.sum(), [(round(float(a),1)+0.0,round(float(b),1)+0.0) for a,b in G[wh]])
# 左半分と右半分の会社で、推定した影響の平均（決定木の最初の分け目のたとえ）
eff=cf.effect(z)
print('推定した影響の平均：左半分 %.2f  右半分 %.2f'%(eff[z[:,0]<0].mean(), eff[z[:,0]>=0].mean()))
print('実際の影響の平均：左半分 %.2f  右半分 %.2f'%(tau[z[:,0]<0].mean(), tau[z[:,0]>=0].mean()))
