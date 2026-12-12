"""ee_py03 リー括弧と BCH の公式：順番で結果が変わる計算（第3章、第10章、第13章）

log(e^X e^Y) = X + Y + [X,Y]/2 + ([X,[X,Y]] − [Y,[X,Y]])/12 + …
冪零なリー代数（ハイゼンベルク代数）では、交換子の交換子が０になり、級数は２つ目の項で終わる。
冪零でないときは、打ち切った残りの大きさを示す必要がある（第10章のアシュビーの指摘）。
"""
import numpy as np
from scipy.linalg import expm, logm

def br(a, b):
    return a @ b - b @ a

# 第3章：３行３列の行列の例。順番を変えると右上の角に１が残る
X = np.zeros((3, 3)); X[0, 1] = 1
Y = np.zeros((3, 3)); Y[1, 2] = 1
diff = expm(X) @ expm(Y) - expm(Y) @ expm(X)
print("e^X e^Y − e^Y e^X =\n", diff.round(6))
assert abs(diff[0, 2] - 1) < 1e-12 and np.abs(diff).sum() - 1 < 1e-12
C = br(X, Y)
assert np.allclose(br(X, C), 0) and np.allclose(br(Y, C), 0)      # 交換子の交換子は０
bch2 = X + Y + C / 2
assert np.allclose(logm(expm(X) @ expm(Y)), bch2)                  # ２つ目の項で正確に終わる
print("ハイゼンベルク代数：BCH の級数は X + Y + [X,Y]/2 で正確に終わる")

# 第13章：交換子が 0.30 なら、順番の違いの効果は ±0.15（１次の近似で [X,Y]/2）
c = 0.30
print(f"交換子 {c:.2f} → 凍結が先なら {-c/2:+.2f}、融通が先なら {+c/2:+.2f}、差 {c:.1f}")
assert abs(c / 2 - 0.15) < 1e-12

# 第10章：冪零でない場合。打ち切った残り（３つ目の項）の大きさを示す
rng = np.random.default_rng(3)
for s in (0.05, 0.2, 0.6):
    P = s * rng.normal(size=(3, 3)); Q = s * rng.normal(size=(3, 3))
    exact = logm(expm(P) @ expm(Q)).real
    two = P + Q + br(P, Q) / 2
    third = (br(P, br(P, Q)) - br(Q, br(P, Q))) / 12
    print(f"作用の大きさ {s:.2f}：２項で打ち切った誤差 {np.linalg.norm(exact - two):.2e}、"
          f"３つ目の項 {np.linalg.norm(third):.2e}、３項の誤差 {np.linalg.norm(exact - two - third):.2e}")
