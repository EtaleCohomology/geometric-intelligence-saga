# 『夜８時のアラーム』補助資料02 第6節：組み合わせ論的ホッジ分解（HodgeRank の考え方）
# 作成：Étale Cohomology　ライセンス：CC BY 4.0
# 5つのブランド A〜E を点、比べた組を線とする。三角形 ABC だけを面として埋める。
# 四角形 B-C-D-E は埋めないので、網の「穴」になる。
# 線の上の流れ（どちらからどちらへどれだけ選ばれたか）を、勾配・回転・調和の３つに分ける。
import numpy as np

V = ['A','B','C','D','E']
E = [('A','B'),('B','C'),('A','C'),('C','D'),('D','E'),('B','E')]
T = [('A','B','C')]
idx = {v:i for i,v in enumerate(V)}
eidx = {e:i for i,e in enumerate(E)}

# 勾配の作用素 grad：点の値 → 線の値（終点 − 始点）
G = np.zeros((len(E), len(V)))
for k,(a,b) in enumerate(E): G[k,idx[a]] = -1; G[k,idx[b]] = 1
# 回転の作用素 curl：線の値 → 面の値（三角形の周を回った和）
C = np.zeros((len(T), len(E)))
for k,(a,b,c) in enumerate(T):
    for (p,q) in [(a,b),(b,c),(c,a)]:
        if (p,q) in eidx: C[k,eidx[(p,q)]] += 1
        else: C[k,eidx[(q,p)]] -= 1
assert np.allclose(C @ G, 0)   # 勾配の流れは、どの三角形でも回転しない

# 観測した流れ（線の向きに、どれだけ多く選ばれたか）
Y = np.array([1.0, 2.0, 2.0, 1.5, 1.0, 0.5])

s, *_ = np.linalg.lstsq(G, Y, rcond=None)      # ブランドの点数（定数の分だけ任意）
grad = G @ s
r = Y - grad
w, *_ = np.linalg.lstsq(C.T, r, rcond=None)
curl = C.T @ w
harm = r - curl

print("ブランドの点数（平均を0にした値）:", ", ".join(f"{v}={x:+.4f}" for v, x in zip(V, s - s.mean())))
for name, f in [('観測', Y), ('勾配', grad), ('回転', curl), ('調和', harm)]:
    print(f"{name}: " + ", ".join(f"{a}{b}={x:+.4f}" for (a,b),x in zip(E, f)))
print("３つの成分の内積（ほぼ0なら直交）:", round(grad@curl,10), round(grad@harm,10), round(curl@harm,10))
print("大きさの２乗:", {k: round(float(v@v),4) for k,v in [('観測',Y),('勾配',grad),('回転',curl),('調和',harm)]})
# 調和の成分を、穴 B→C→D→E→B を一周して足す
loop = [('B','C'),('C','D'),('D','E'),('E','B')]
tot = sum(harm[eidx[e]] if e in eidx else -harm[eidx[(e[1],e[0])]] for e in loop)
print(f"調和の成分を、穴のまわりで一周して足した値: {tot:+.4f}")
