# 『夜８時のアラーム』補助資料02 第3節：順番を入れ替えたときの利益の差を、
#   st × { dω(X, Y) + ω([X, Y]) } と比べる
# 作成：Étale Cohomology　ライセンス：CC BY 4.0
# 2次元の地図（座標 x, y）で、施策の流れを X = ∂x、Y = x ∂y とする。[X, Y] = ∂y になる
# 利益の変化を ω = y dx + x^2 dy とする。dω = (2x − 1) dx∧dy
import numpy as np

def flow_X(p, s):            # X = ∂x の流れ
    return np.array([p[0]+s, p[1]])
def flow_Y(p, t):            # Y = x ∂y の流れ（x は変わらない）
    return np.array([p[0], p[1]+p[0]*t])

def integrate(path, n=20000):
    # path: [0,1] → 地図の点。ω = y dx + x^2 dy を台形則で積分する
    u = np.linspace(0, 1, n+1)
    P = np.array([path(a) for a in u])
    x, y = P[:,0], P[:,1]
    dx, dy = np.diff(x), np.diff(y)
    xm, ym = (x[1:]+x[:-1])/2, (y[1:]+y[:-1])/2
    return np.sum(ym*dx + xm**2*dy)

def seg_X(p, s): return lambda a: flow_X(p, s*a)
def seg_Y(p, t): return lambda a: flow_Y(p, t*a)

def profit(p0, first, second, s, t):
    total = 0.0; p = p0.copy()
    for kind, amt in [(first, s if first=='X' else t), (second, s if second=='X' else t)]:
        seg = seg_X(p, amt) if kind=='X' else seg_Y(p, amt)
        total += integrate(seg)
        p = seg(1.0)
    return total, p

p0 = np.array([1.0, 0.0])
for s, t in [(0.1, 0.1), (0.05, 0.05), (0.02, 0.02)]:
    a, pa = profit(p0, 'X', 'Y', s, t)
    b, pb = profit(p0, 'Y', 'X', s, t)
    x = p0[0]
    Xv = np.array([1.0, 0.0]); Yv = np.array([0.0, x])
    domega = (2*x - 1)*(Xv[0]*Yv[1] - Xv[1]*Yv[0])
    omega_bracket = x**2 * 1.0   # [X, Y] = ∂y、ω(∂y) = x^2
    pred = s*t*(domega + omega_bracket)
    print(f"s=t={s}: 差 = {a-b:+.6f}, st×(dω(X,Y)+ω([X,Y])) = {pred:+.6f}, 比 = {(a-b)/pred:.3f}, 到着点のずれ = {np.round(pa-pb,6)}")
