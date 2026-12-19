# フィッシャー計量で測る、割合と割合の距離
# ２つの選び方の割合 (p, 1-p) と (q, 1-q) の距離（フィッシャー・ラオ距離）
#   d = 2 arccos( √(p q) + √((1-p)(1-q)) )
import numpy as np

def fisher_rao(p, q):
    c = np.sqrt(p * q) + np.sqrt((1 - p) * (1 - q))
    return 2 * np.arccos(np.clip(c, -1, 1))

for p, q in [(0.01, 0.06), (0.50, 0.55), (0.90, 0.95)]:
    print(f"{p:.2f} → {q:.2f}: ふつうの差 {q - p:.2f}  "
          f"フィッシャーの距離 {fisher_rao(p, q):.4f}")

assert fisher_rao(0.01, 0.06) > fisher_rao(0.50, 0.55)
