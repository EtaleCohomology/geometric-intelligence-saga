# 『夜８時のアラーム』補助資料02 第2節：ストークスの定理を数で確認する
# 作成：Étale Cohomology　ライセンス：CC BY 4.0
# ω = -y dx + x dy を、半径 r の円の周で積分した値と、円の中で dω = 2 dx∧dy を積分した値を比べる
import numpy as np

def line_integral(r, n=200000):
    t = np.linspace(0.0, 2*np.pi, n, endpoint=False)
    dt = 2*np.pi/n
    x, y = r*np.cos(t), r*np.sin(t)
    dx, dy = -r*np.sin(t)*dt, r*np.cos(t)*dt
    return np.sum(-y*dx + x*dy)

def area_integral(r, n=2000):
    # 極座標で、2 × (円の面積) を数値積分する
    rr = (np.arange(n)+0.5)*(r/n)
    return np.sum(2*rr*(r/n))*2*np.pi

for r in [1.0, 2.0]:
    print(f"半径 {r}: 周の積分 = {line_integral(r):.6f}, 中の積分 = {area_integral(r):.6f}, 2πr^2 = {2*np.pi*r*r:.6f}")
