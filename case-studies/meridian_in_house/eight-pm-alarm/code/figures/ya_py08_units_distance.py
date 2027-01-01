# 『夜８時のアラーム』補助資料02 第9節：単位を変えると、答えが入れ替わる
# 作成：Étale Cohomology　ライセンス：CC BY 4.0
import numpy as np
dQ_month = np.array([6.0, 0.5]); dR = np.array([0.0, 3.0])
dQ_week = np.array([1.5, 0.5])
plain = lambda d: float(np.sqrt(d@d))
print(f"月あたり: P-Q = {plain(dQ_month):.4f}, P-R = {plain(dR):.4f}")
print(f"週あたり: P-Q = {plain(dQ_week):.4f}, P-R = {plain(dR):.4f}")
g_week = np.diag([16.0, 1.0])
print(f"週あたりで重み g = diag(16, 1): P-Q = {np.sqrt(dQ_week@g_week@dQ_week):.4f}, P-R = {np.sqrt(dR@g_week@dR):.4f}")
# マハラノビス距離：架空のばらつき（共分散行列）で、単位の取り方によらないことを確認する
S_month = np.array([[9.0, 0.6],[0.6, 1.0]])
A = np.diag([0.25, 1.0])                  # 月 → 週の座標の取り替え
S_week = A @ S_month @ A.T
m = lambda d, S: float(np.sqrt(d @ np.linalg.inv(S) @ d))
print(f"マハラノビス距離: 月 P-Q = {m(dQ_month,S_month):.4f}, 週 P-Q = {m(dQ_week,S_week):.4f}")
