# 『濁った帰り道』第2章・第7章：音の方向と、うわさの出どころ
# (1) 両耳の時間差と、方向のぶれ（空気中と水中）
import numpy as np
d=0.20
for name,c in [('空気中',340.0),('水中',1500.0)]:
    itd=d/c; blur=np.degrees(np.arcsin(min(1,10e-6*c/d)))  # 脳が見分けられる時間差を 10 マイクロ秒として、真正面での角度のぶれ
    print('%s：真横からの時間差 %.3f ミリ秒、真正面での方向のぶれ 約 %.1f 度'%(name,1000*itd,blur))
print('音速の比 %.1f 倍'%(1500/340))
# (2) うわさの出どころの候補（架空のネットワークでの例。Pinto, Thiran, Vetterli 2012 の考え方を簡単にしたもの）
# 販売店とダイバーのつながり 400 点。うわさは１つの辺を平均 30 分で伝わる（ばらつき ±10 分）
# 観測点：問い合わせの時刻を記録している販売店 40 店。時刻は細かさ Δ で丸めて記録される
# 候補：その点を出どころとしたときの「観測点どうしの到着時刻の差」の予測が、記録と丸めの幅の中で合う点
import networkx as nx, numpy as np
rng=np.random.default_rng(7)
G=nx.connected_watts_strogatz_graph(400,6,0.1,seed=7)
tau,jit=30.0,10.0
obs=rng.choice(400,40,replace=False)
dist=dict(nx.all_pairs_shortest_path_length(G))
def trial(src,Delta):
    # 実際の到着時刻（各辺に遅れのばらつき）
    w={e:max(5.0,rng.normal(tau,jit)) for e in G.edges()}
    nx.set_edge_attributes(G,{e:v for e,v in w.items()},'t')
    t=nx.single_source_dijkstra_path_length(G,src,weight='t')
    rec=np.array([np.floor(t[o]/Delta)*Delta for o in obs])  # 丸めて記録
    cands=[]
    for c in G.nodes():
        pred=np.array([dist[c][o]*tau for o in obs])
        # 時刻の差で比べる（出発の時刻は分からないので、平均をそろえる）
        r=(rec-rec.mean())-(pred-pred.mean())
        tol=Delta+2*jit*np.sqrt(max(1,np.mean(pred)/tau))
        if np.all(np.abs(r)<=tol): cands.append(c)
    return len(cands), src in cands
for Delta,name in [(1440,'１日単位'),(60,'１時間単位'),(10,'10分単位')]:
    res=[trial(int(rng.integers(400)),Delta) for _ in range(30)]
    n=[a for a,_ in res]; hit=sum(b for _,b in res)
    print(f'{name}: 候補の数の中央値 {int(np.median(n))}（最小{min(n)}、最大{max(n)}）、実際の出どころが候補に入った割合 {hit}/30')
print('伝わる速さ×時刻の細かさ（辺の数で）：１日単位',1440/tau,'、１時間単位',60/tau,'、10分単位',round(10/tau,2))
