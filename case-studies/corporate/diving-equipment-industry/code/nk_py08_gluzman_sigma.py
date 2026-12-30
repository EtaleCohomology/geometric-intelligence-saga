# 『濁った帰り道』第8章　Gluzman さんの窓：本社と現場のつながり（値はすべて架空の聞き取りの読み）
# Σ = o・h・K ／（I・e^(1−K)）
import itertools, math, statistics as st
raters=['社長','営業所の技術担当','インストラクター','販売店']
data={
 '2039 年秋':  {'o':[0.7,0.6,0.5,0.6],'I':[0.6,0.8,1.2,1.0],'h':[0.3,0.2,0.1,0.2],'K':[0.9,0.8,0.7,0.8]},
}
S=lambda o,I,h,K: o*h*K/(I*math.exp(1-K))
for t,d in data.items():
    m={a:st.mean(v) for a,v in d.items()}
    sm=S(m['o'],m['I'],m['h'],m['K'])
    combos=[S(o,I,h,K) for o,I,h,K in itertools.product(d['o'],d['I'],d['h'],d['K'])]
    combos.sort(); n=len(combos)
    lo,hi=combos[int(0.1*n)],combos[int(0.9*n)-1]
    print(t,' 平均の読み:',{a:round(v,3) for a,v in m.items()},' Σ(平均の読み)=',round(sm,3),
          ' 読みの組み合わせ256通りの Σ：最小',round(combos[0],3),'最大',round(combos[-1],3),'中央の80%',round(lo,3),'〜',round(hi,3))
    # 各読み手だけの Σ
    for i,r in enumerate(raters): print('   ',r,round(S(d['o'][i],d['I'][i],d['h'][i],d['K'][i]),3))
# どの軸を動かすと Σ がいちばん大きく変わるか：
# ほかの軸は平均の読みのまま、１つの軸だけを４人の読みのいちばん悪い値からいちばんよい値へ動かす
d=data['2039 年秋']; m={a:st.mean(v) for a,v in d.items()}
for ax in 'oIhK':
    lo,hi=dict(m),dict(m)
    if ax=='I': lo[ax],hi[ax]=max(d[ax]),min(d[ax])   # I は小さいほど Σ が大きい
    else: lo[ax],hi[ax]=min(d[ax]),max(d[ax])
    print('  %s を %.1f から %.1f へ動かすと、Σ は %.2f 倍'%(ax,lo[ax],hi[ax],S(**hi)/S(**lo)))
