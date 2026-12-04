"""『十一の点検』第4章：穴の数の安定性（11の点検の４）。

雑音のある円から点を取り、近さの基準（半径）を少しずつ大きくしながら、穴が生まれて消えるまでを追う
（パーシステント・ホモロジー。ripser を使う）。長く生き残る穴が１つだけなら、本物の穴は１つ。
点を少し動かしても、長く生き残る穴の数は変わらない（安定性）。
"""
import numpy as np
from ripser import ripser
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
rng = np.random.default_rng(1)


def noisy_circle(n, noise):
    t = rng.uniform(0, 2 * np.pi, n)
    return np.c_[np.cos(t), np.sin(t)] + rng.normal(0, noise, (n, 2))


X = noisy_circle(150, 0.06)
dgm1 = ripser(X)["dgms"][1]
life = dgm1[:, 1] - dgm1[:, 0]
long = int(np.sum(life > 0.5))
print("１次の穴の寿命（長い順に５つ）:", np.round(np.sort(life)[::-1][:5], 3))
print("寿命が 0.5 を超える穴の数:", long)
assert long == 1

counts = []
for trial in range(5):                      # 点を少し動かしても、長く生き残る穴は１つのまま
    Y = X + rng.normal(0, 0.02, X.shape)
    d = ripser(Y)["dgms"][1]
    counts.append(int(np.sum(d[:, 1] - d[:, 0] > 0.5)))
print("点を少し動かした５回の、長く生き残る穴の数:", counts)
assert all(c == 1 for c in counts)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
axes[0].scatter(X[:, 0], X[:, 1], s=8, color="#2b7bb9")
axes[0].set_aspect("equal"); axes[0].set_title("雑音のある円から取った点（150個）")
ax = axes[1]
mx = dgm1[:, 1].max() * 1.1
ax.plot([0, mx], [0, mx], "--", color="#999")
ax.scatter(dgm1[:, 0], dgm1[:, 1], color="#c0392b", s=18)
ax.set_xlabel("穴が生まれた半径"); ax.set_ylabel("穴が消えた半径")
ax.set_title("穴の図：対角線から遠い点が、本物の穴")
fig.tight_layout()
save(fig, "jt_py05_persistence.jpg")
