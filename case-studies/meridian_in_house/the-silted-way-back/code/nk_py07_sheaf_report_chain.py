# 『濁った帰り道』第8章：報告の連鎖を、セルラー層として描く（数はすべて架空の例）
# 頂点：インストラクター I・販売店 D・営業所 O・本社 H・品質保証部 Q。茎は１次元（ひと月の苦情の件数）
# 営業所 O だけは「１週間あたりの平均」で報告するので、月の件数に直すときに４を掛ける
import numpy as np
V=['I','D','O','H','Q']
x={'I':12,'D':11,'O':1.5,'H':6,'Q':12}
E=[('I','D',1,1),('D','O',1,4),('O','H',4,1),('H','Q',1,1),('Q','I',1,1)]   # (u, v, u の換算, v の換算)
idx={k:i for i,k in enumerate(V)}
def coboundary(E):
    d=np.zeros((len(E),len(V)))
    for r,(u,v,a,b) in enumerate(E): d[r,idx[u]]=a; d[r,idx[v]]=-b
    return d
tot=0
for u,v,a,b in E:
    diff=a*x[u]-b*x[v]; tot+=diff*diff; print('%s → %s：%g と %g、食い違い %g'%(u,v,a*x[u],b*x[v],abs(diff)))
print('層ラプラシアンのエネルギー（食い違いの二乗の和）：',tot)
d=coboundary(E); L=d.T@d; xv=np.array([x[k] for k in V],float)
print('行列で計算した xᵀ L x：',xv@L@xv)
for label,EE in [('換算表が正しい場合',E),('営業所が本社へ送るときに 4.33 を掛けた場合',[('I','D',1,1),('D','O',1,4),('O','H',4.33,1),('H','Q',1,1),('Q','I',1,1)])]:
    h=1.0  # 一周して換算し直したとき、元の数の何倍に戻るか
    for u,v,a,b in EE: h*=b/a
    dd=coboundary(EE); rk=np.linalg.matrix_rank(dd)
    print('%s：一周の倍率 %.3f、H⁰ の次元 %d、H¹ の次元 %d'%(label,h,len(V)-rk,len(EE)-rk))
# 地球儀の上の平行移動：北極→赤道→経度 90 度東→北極で囲む面の広さ（半径１の球）
print('囲む面の広さ %.4f（π/2 = %.4f）→ 向きは %.0f 度回る'%(4*np.pi/8,np.pi/2,np.degrees(4*np.pi/8)))
