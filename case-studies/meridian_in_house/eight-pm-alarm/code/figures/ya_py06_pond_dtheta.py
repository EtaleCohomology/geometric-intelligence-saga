# 『夜８時のアラーム』補助資料02 第4節：池のまわりを一周したときの dθ の積分
# 作成：Étale Cohomology　ライセンス：CC BY 4.0
# dθ = (−y dx + x dy)/(x^2 + y^2) は、原点（池）を除いた平面で閉形式だが、完全形式ではない
import numpy as np

def loop_integral(cx, cy, r, n=200000):
    t = np.linspace(0, 2*np.pi, n, endpoint=False); dt = 2*np.pi/n
    x, y = cx + r*np.cos(t), cy + r*np.sin(t)
    dx, dy = -r*np.sin(t)*dt, r*np.cos(t)*dt
    return np.sum((-y*dx + x*dy)/(x**2 + y**2))

print(f"池を囲む輪（中心0, 半径1）: {loop_integral(0,0,1):.6f}  （2π = {2*np.pi:.6f}）")
print(f"池を囲む輪（中心0.3,0.2, 半径2）: {loop_integral(0.3,0.2,2):.6f}")
print(f"池を囲まない輪（中心3,0, 半径1）: {loop_integral(3,0,1):.6f}")
