# 第7章・第9章：りんごとみかんの経済（２人の家計、２つの品物）の均衡の数と、折れ目
# 補助資料02の第11節、補助資料03の第5節
import numpy as np

SIGMA = 0.2          # 代替の弾力性 1/(1-r)。r = -4
A1, A2 = 0.9, 0.02   # 家計1 はりんごを、家計2 はみかんを好む（自分の持つ果物を好む）

def apple_demand(p, a, w):
    """CES の好みの家計が、所得 w のときに欲しがるりんごの量（みかんの価格は１、りんごの価格は p）"""
    s = SIGMA
    return w * a**s * p**(-s) / (a**s * p**(1 - s) + (1 - a)**s)

def excess_demand(p, e):
    """超過需要：２人が欲しがるりんごの量の合計から、あるりんごの量 e を引いた数"""
    return apple_demand(p, A1, p * e) + apple_demand(p, A2, 1.0) - e

GRID = np.logspace(-4, 4, 800001)   # 価格 0.0001〜10,000 を、対数で等しい間隔に 800,001 点

def equilibria(e, f=excess_demand):
    z = f(GRID, e)
    i = np.where(np.sign(z[:-1]) * np.sign(z[1:]) < 0)[0]
    return GRID[i]

print("家計1 のりんごの量   均衡の数   均衡の価格")
for e in [0.78, 0.79, 0.80, 0.81, 0.82, 0.83, 0.84]:
    eq = equilibria(e)
    print(f"{e:.2f}                 {len(eq)}          {', '.join(f'{x:.2f}' for x in eq)}")

# 跳び：高い価格の均衡が 0.83 と 0.84 の間で消える
print("\n0.83 の高い価格の均衡と、0.84 の均衡：", round(equilibria(0.83)[-1], 2), "→", round(equilibria(0.84)[0], 2))

# 安定かどうか：超過需要が価格とともに減るなら、ふつうの調整（欲しがる量が多ければ値上がり）で戻る
print("\n0.80 の３つの均衡の、超過需要の傾き（負なら戻る、正なら離れる）")
for p in equilibria(0.80):
    h = 1e-6 * p
    print(f"  価格 {p:.2f}：傾き {(excess_demand(p + h, 0.80) - excess_demand(p - h, 0.80)) / (2 * h):+.4f}")

# 折れ返りの点（自然な射影の特異点）を、細かい刻みで探す
es = np.round(np.arange(0.780, 0.8401, 0.001), 3)
n = [len(equilibria(e)) for e in es]
for k in range(1, len(es)):
    if n[k] != n[k - 1]:
        print(f"均衡の数が {n[k-1]} から {n[k]} に変わる：家計1 のりんごの量 {es[k-1]:.3f} と {es[k]:.3f} の間")

# 比べるために：２人の好みを平均した１人の家計（a = 0.46）が、りんご e とみかん１を持つ経済
def rep_excess(p, e, a=(A1 + A2) / 2):
    return apple_demand(p, a, p * e + 1.0) - e

print("\n代表的な家計（a = 0.46）の経済")
for e in [0.78, 0.81, 0.84]:
    eq = equilibria(e, rep_excess)
    print(f"  りんご {e:.2f}：均衡の数 {len(eq)}、価格 {', '.join(f'{x:.2f}' for x in eq)}")
