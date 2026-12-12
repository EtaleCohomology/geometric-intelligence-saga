"""ee_py12 割合の座標の定規：フィッシャー計量（第8章、第13章）

割合（合わせて１）の小さな変化 dp の長さの２乗は Σ dp_i^2 / p_i。
２つの割合の分布の距離は 2 arccos( Σ sqrt(p_i q_i) )（単体を球の一部に写したときの大円の長さ）。
"""
import numpy as np

q = lambda p, dp: dp**2 / p
print(f"１％→３％：{q(0.01, 0.02):.4f}、50％→52％：{q(0.5, 0.02):.4f}")
assert abs(q(0.01, 0.02) - 0.04) < 1e-12 and abs(q(0.5, 0.02) - 0.0008) < 1e-12

# すべての国の項を足す（第8章のアシュビーの指摘）：ほかの国の１つが 49％→47％
full1 = q(0.01, 0.02) + q(0.49, -0.02)
full2 = q(0.50, 0.02) + q(0.49, -0.02)
print(f"すべての項を足すと：１％→３％ {full1:.4f}、50％→52％ {full2:.4f}")
assert round(full1, 3) == 0.041 and round(full2, 4) == 0.0016

def fisher(p, r):
    return 2 * np.arccos(np.clip(np.sum(np.sqrt(np.multiply(p, r))), -1, 1))
p = (0.70, 0.25, 0.05); r1 = (0.60, 0.25, 0.15); r2 = (0.60, 0.35, 0.05)
e1, e2 = np.linalg.norm(np.subtract(p, r1)), np.linalg.norm(np.subtract(p, r2))
f1, f2 = fisher(p, r1), fisher(p, r2)
print(f"第13章：ふつうの距離 {e1:.3f}、{e2:.3f}／フィッシャー計量の距離 {f1:.3f}、{f2:.3f}")
assert round(e1, 3) == round(e2, 3) == 0.141 and round(f1, 3) == 0.351 and round(f2, 3) == 0.221
