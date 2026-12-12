"""ee_py06 専門家の座標（単位立方体）からの写像と、引き戻し計量（第8章）

専門家が定義した４つの軸は、それぞれ０から１の値を取るので、空間は４次元の単位立方体（角のある多様体）になる。
立方体から地図（ここでは架空の35次元の空間）への写像 φ のヤコビ行列 J から、g = J^T J を作る（方法２）。
ある場所で長さが０になる向き（g の固有値が０に近い向き）があれば、その場所は定規の地図から外す（第8章の長谷部の指摘）。
"""
import numpy as np

rng = np.random.default_rng(8)
W = rng.normal(size=(35, 4)) / np.sqrt(35)
V = rng.normal(size=(35, 4)) / np.sqrt(35)

def phi(x):
    # ４つ目の軸の効き方が、１つ目の軸が小さい場所で弱まる（架空の写像）
    y = x.copy(); y[3] = x[3] * x[0] ** 2
    return W @ y + 0.3 * np.tanh(V[:, :3] @ x[:3])

def jac(x, h=1e-6):
    return np.stack([(phi(x + h * e) - phi(x - h * e)) / (2 * h) for e in np.eye(4)], axis=1)

pts = rng.uniform(0, 1, size=(400, 4))
mins = []
for x in pts:
    J = jac(x); g = J.T @ J
    mins.append(np.linalg.eigvalsh(g)[0])
mins = np.array(mins)
thr = 1e-3
bad = pts[mins < thr]
print(f"調べた点 {len(pts)}、長さがほぼ０の向きがある点 {len(bad)}（g の最小固有値 < {thr}）")
print(f"その点の１つ目の軸の値：最大 {bad[:,0].max():.2f}" if len(bad) else "")
assert len(bad) > 0 and bad[:, 0].max() < 0.2      # つぶれるのは、１つ目の軸が小さい場所だけ
# 立方体の角：軸の値が０か１に貼りつく点では、片側にしか動けない
corner = np.array([1.0, 1.0, 0.0, 1.0])
print("角の点", corner, "では、各軸を片側にしか動かせない（角のある多様体）")
