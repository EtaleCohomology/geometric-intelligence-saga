"""『持ちこたえる多様体』第8章：産業連関の考え方で、機能停止の波及を数える（Haimes と Jiang、2001 年の模型）。

架空の５つの産業。A[i, j] は、産業 j が完全に止まったときに、産業 i が止まる割合。
止まった割合 q は、最初の打撃 c から、q = c + Ac + A²c + … = (I − A)⁻¹ c。
和が落ち着く条件は、A のいちばん大きい固有値（スペクトル半径）が１より小さいこと。
"""
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()

IND = ["電力", "通信", "金融", "物流", "医療"]
#              電力  通信  金融  物流  医療   ← 止まった産業
A = np.array([[0.00, 0.10, 0.02, 0.05, 0.00],   # 電力が受ける
              [0.40, 0.00, 0.02, 0.02, 0.00],   # 通信が受ける
              [0.20, 0.40, 0.00, 0.05, 0.00],   # 金融が受ける
              [0.25, 0.20, 0.10, 0.00, 0.00],   # 物流が受ける
              [0.30, 0.20, 0.05, 0.25, 0.00]])  # 医療が受ける
c = np.array([0.20, 0, 0, 0, 0])                # 電力の 20％ が止まる


def spread(A, c, waves=60):
    total = c.copy(); w = c.copy(); hist = [c.copy()]
    for _ in range(waves):
        w = A @ w; total += w; hist.append(total.copy())
    return total, hist


q, hist = spread(A, c)
q_exact = np.linalg.solve(np.eye(5) - A, c)
rho = max(abs(np.linalg.eigvals(A)))
w1 = A @ c; w2 = A @ w1
print("１回目の波:", {k: f"{v:.2%}" for k, v in zip(IND, w1)})
print("２回目の波:", {k: f"{v:.2%}" for k, v in zip(IND, w2)})
print("落ち着いた値:", {k: f"{v:.1%}" for k, v in zip(IND, q_exact)}, f"いちばん大きい固有値 {rho:.3f}")
assert np.allclose(q, q_exact)
assert np.allclose(w1, [0, 0.08, 0.04, 0.05, 0.06])
assert abs(w2[4] - 0.0305) < 1e-12 and abs(w2[0] - 0.0113) < 1e-12
assert [round(v, 3) for v in q_exact] == [0.215, 0.089, 0.083, 0.080, 0.106] and round(rho, 2) == 0.33

# 通信局に予備の電源を置く：電力が止まったときに通信が止まる割合 0.40 → 0.10
B = A.copy(); B[1, 0] = 0.10
q2 = np.linalg.solve(np.eye(5) - B, c); rho2 = max(abs(np.linalg.eigvals(B)))
print("予備の電源あり:", {k: f"{v:.1%}" for k, v in zip(IND, q2)}, f"いちばん大きい固有値 {rho2:.3f}")
assert [round(v, 3) for v in q2] == [0.206, 0.023, 0.054, 0.062, 0.085] and round(rho2, 2) == 0.26

# ペロン・フロベニウス：波の大きさは、長い目で見ると１回ごとに約 rho 倍になる
ratios = [np.abs(np.linalg.matrix_power(A, k + 1) @ c).sum() / np.abs(np.linalg.matrix_power(A, k) @ c).sum() for k in range(1, 12)]
print("波の大きさの比（回ごと）:", np.round(ratios, 3))
assert abs(ratios[-1] - rho) < 0.01

fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
x = np.arange(5)
ax[0].bar(x - 0.2, q_exact * 100, 0.4, color="#c53030", label=f"予備の電源なし（固有値 {rho:.2f}）")
ax[0].bar(x + 0.2, q2 * 100, 0.4, color="#2f855a", label=f"通信局に予備の電源（固有値 {rho2:.2f}）")
ax[0].set_xticks(x, IND); ax[0].set_ylabel("波が落ち着いたあとに止まっている割合（％）")
ax[0].legend(fontsize=8); ax[0].set_title("電力の 20％ が止まったとき（架空の表）", fontsize=10)
H = np.array(hist[:8]) * 100
for i, col in enumerate(["#c53030", "#2b6cb0", "#805ad5", "#dd6b20", "#2f855a"]):
    ax[1].plot(range(8), H[:, i], "o-", ms=3.5, color=col, label=IND[i])
ax[1].set_xlabel("足した波の回数"); ax[1].set_ylabel("止まっている割合（％）")
ax[1].legend(fontsize=8); ax[1].set_title("波を足すごとに、合計が落ち着いていく", fontsize=10)
save(fig, "cr_py10_input_output.jpg")
