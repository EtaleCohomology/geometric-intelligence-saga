# 均衡の数が変わる：超過需要（買いたい量 − 売りたい量）が０になる価格が均衡価格
# 説明のための例：z(p) = −(p − 1)(p − 2)(p − 3) + b
#   p：りんごの価格（みかん１個を１としたとき）
#   b：取引を始める前に一人一人が持っている品物の量が変わったことで、超過需要が上下にずれる量
import numpy as np

def equilibria(b):
    # −(p−1)(p−2)(p−3) + b = 0  ⇔  p^3 − 6p^2 + 11p − 6 − b = 0
    r = np.roots([1, -6, 11, -6 - b])
    return sorted(x.real for x in r if abs(x.imag) < 1e-9)

for b in [0.0, 0.2, 0.38, 0.3849, 0.39, 0.6]:
    eq = equilibria(b)
    print(f"b = {b:.4f}: 均衡の数 {len(eq)}  価格 {[round(float(x), 3) for x in eq]}")

b_crit = 2 / (3 * np.sqrt(3))
print(f"均衡の数が変わる b = {b_crit:.4f}（そのとき２つの均衡価格が {2 - 1/np.sqrt(3):.3f} で重なる）")
assert len(equilibria(0.38)) == 3 and len(equilibria(0.39)) == 1
