# 第5章：施策の順番の差（リー括弧の 0.5）を、会社が自分で順番を選んだ記録から推定する
# 素朴な比較、１つ目の選択だけの調整、逐次の逆確率の重み付け（Robins, Hernán & Brumback 2000）を比べる
# 補助資料02の第8節、補助資料03の第4節
import sys
import numpy as np

sig = lambda t: 1 / (1 + np.exp(-t))

def logit_fit(X, t, it=50):
    """ロジスティック回帰（ニュートン法）。確率を返す関数を返す"""
    X = np.c_[np.ones(len(X)), X]; b = np.zeros(X.shape[1])
    for _ in range(it):
        p = sig(X @ b); W = p * (1 - p)
        b += np.linalg.solve((X * W[:, None]).T @ X, X.T @ (t - p))
    return lambda Z: sig(np.c_[np.ones(len(Z)), Z] @ b)

def simulate(seed=7, n=200000, k1=0.8, k2=(0.3, 0.6, 0.5)):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=n)                                # 会社の体力（財務基盤と人的余力）
    x1 = q + 0.5 * rng.normal(size=n); y1 = np.zeros(n)   # 初めの状態
    A = lambda x, y: (x + 1.0, y)                         # 施策Ａ：横に１だけ押す
    B = lambda x, y: (x, y + 0.5 * x)                     # 施策Ｂ：縦に、横の位置の半分だけ押す
    eps = [0.5 * rng.normal(size=n) for _ in range(3)]
    def run(firstA, second):
        x, y = np.where(firstA, A(x1, y1)[0], B(x1, y1)[0]), np.where(firstA, A(x1, y1)[1], B(x1, y1)[1])
        x2 = x + 0.3 * q + eps[0]; y2 = y + 0.5 * q + eps[1]   # １つ目のあと、状態は体力に引かれて動く
        xs = np.where(firstA, B(x2, y2)[0], A(x2, y2)[0]); ys = np.where(firstA, B(x2, y2)[1], A(x2, y2)[1])
        x3 = np.where(second, xs, x2); y3 = np.where(second, ys, y2)
        return y3 + 0.8 * q + eps[2], x2, y2                   # 業績
    one = np.ones(n, bool)
    true = run(one, one)[0].mean() - run(~one, one)[0].mean()  # 全社に Ａ→Ｂ と Ｂ→Ａ をさせた差
    firstA = rng.random(n) < sig(k1 * x1)                      # 体力のある会社ほどＡを先に選ぶ
    _, x2, y2 = run(firstA, one)
    second = rng.random(n) < sig(k2[0] + k2[1] * y2 + k2[2] * x2)   # ２つ目は途中の状態で決まる
    Y = run(firstA, second)[0]
    ab = firstA & second; ba = (~firstA) & second
    naive = Y[ab].mean() - Y[ba].mean()
    fA = logit_fit(x1[:, None], firstA)
    f2 = logit_fit(np.c_[x2, y2, firstA], second)
    p1 = np.where(firstA, fA(x1[:, None]), 1 - fA(x1[:, None]))
    wm = lambda w: np.sum(w[ab] * Y[ab]) / np.sum(w[ab]) - np.sum(w[ba] * Y[ba]) / np.sum(w[ba])
    half = wm(1 / p1)                                          # １つ目の選択だけを調整
    ipw = wm(1 / (p1 * f2(np.c_[x2, y2, firstA])))             # 両方を調整（逐次の逆確率の重み付け）
    return true, naive, half, ipw

if __name__ == "__main__":
    t, a, h, w = simulate(7)
    print(f"決めておいた答え（順番の差）  {t:.2f}")
    print(f"素朴な比較                    {a:.2f}")
    print(f"１つ目の選択だけを調整        {h:.2f}")
    print(f"逐次の逆確率の重み付け        {w:.2f}")
    print("乱数の種を変えた、逐次の逆確率の重み付け：",
          ", ".join(f"種 {s}: {simulate(s)[3]:.2f}" for s in (7, 1, 2, 3)))
    print("選び方が状態に強く左右される設定（係数を４倍）：",
          ", ".join(f"種 {s}: {simulate(s, k1=3.2, k2=(1.2, 2.4, 2.0))[3]:.2f}" for s in (7, 1, 2, 3)))
