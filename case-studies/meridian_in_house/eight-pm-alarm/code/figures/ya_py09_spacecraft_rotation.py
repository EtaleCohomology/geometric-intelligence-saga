# 『夜８時のアラーム』補助資料02 第10節：回して戻しても、わずかに回りが残る（リー括弧）
# 作成：Étale Cohomology　ライセンス：CC BY 4.0
import numpy as np
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
for s,t in [(0.1,0.1),(0.05,0.05),(0.02,0.03)]:
    M = Ry(-t) @ Rx(-s) @ Ry(t) @ Rx(s)          # 横→縦→横を戻す→縦を戻す
    ang = np.arccos(np.clip((np.trace(M)-1)/2, -1, 1))
    axis = np.array([M[2,1]-M[1,2], M[0,2]-M[2,0], M[1,0]-M[0,1]]); axis = axis/np.linalg.norm(axis)
    print(f"s={s}, t={t}: 残る回転の角度 = {ang:.6f}（st = {s*t:.6f}）、回転の軸 = {np.round(axis,4)}")
