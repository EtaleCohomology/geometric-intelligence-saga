"""ee_py10 時計の合わない記録の貼り合わせ（第6章）

４つの時計（車の記録用のカメラ、携帯電話の網、ヘレンさんの電話、ガソリンスタンドの防犯カメラ）が、
同じ出来事に付けた時刻の差を線の上に置く。時計のずれだけなら、輪を１周すると差は打ち消し合う。
最小二乗法で４つの時計のずれを決め、輪の食い違いを調べる。数値は物語の中の架空の値である。
"""
import numpy as np

names = ["記録用のカメラ", "携帯電話の網", "ヘレンさんの電話", "防犯カメラ"]
true_off = np.array([193.0, 0.0, 2.0, -46.0])     # 秒。携帯電話の網の時計を基準（３分13秒進み、46秒遅れ、２秒進み）
edges = [(0, 3), (0, 1), (1, 3), (1, 2)]
noise = np.array([0.1, -0.1, -0.1, 0.0])
obs = np.array([true_off[j] - true_off[i] for i, j in edges]) + noise

def fit(obs, ref=1, n=4):
    D = np.zeros((len(edges), n))
    for k, (i, j) in enumerate(edges): D[k, i], D[k, j] = -1, 1
    keep = [c for c in range(n) if c != ref]
    x, *_ = np.linalg.lstsq(D[:, keep], obs, rcond=None)
    off = np.zeros(n); off[keep] = x
    return off, obs - D @ off

loop = lambda o: o[0] - o[2] - o[1]        # 0→3、3←1、1←0 の輪
off, r = fit(obs)
print("推定した時計のずれ（秒）：", {k: float(v) for k, v in zip(names, off.round(1))})
print(f"輪を１周した食い違い：{loop(obs):.1f} 秒")
assert abs(loop(obs) - 0.3) < 1e-9
assert np.allclose(off.round(0), true_off)

# ９分の食い違いが残る届け：最小二乗法は、輪の３本の線に３分ずつ割り振る
obs2 = obs.copy(); obs2[0] += 540
off2, r2 = fit(obs2)
print(f"９分の届け：輪の食い違い {loop(obs2)/60:.1f} 分、線ごとの残差 {(r2[:3]/60).round(2)} 分")
assert abs(loop(obs2) - 540.3) < 1e-6 and np.allclose(np.abs(r2[:3]), 180.1, atol=0.1)
print("→ 時計のずれだけでは説明できない。どの線がおかしいかは、輪１つだけでは決まらない")
