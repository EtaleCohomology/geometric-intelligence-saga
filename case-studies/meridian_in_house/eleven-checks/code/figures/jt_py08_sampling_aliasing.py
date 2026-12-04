"""『十一の点検』第6章：標本化定理と折り返し。

いちばん速い揺れの、１周期の半分より短い間隔で点を取れば、連続な信号を戻せる。
9 Hz の揺れを 1 秒に 10 回（0.1 秒ごと）しか取らないと、1 Hz の遅い揺れと見分けがつかない（折り返し）。
1 秒に 25 回取れば、9 Hz の揺れとして見える。
"""
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
f = 9.0
t = np.linspace(0, 1, 2000)
ts_slow = np.arange(0, 1.0001, 1 / 10)
ts_fast = np.arange(0, 1.0001, 1 / 25)
slow = np.sin(2 * np.pi * f * ts_slow)
alias = -np.sin(2 * np.pi * 1.0 * ts_slow)        # 9 Hz を 10 Hz で取ると、1 Hz の揺れ（向きは逆）と同じ値
assert np.allclose(slow, alias, atol=1e-9)
print("1 秒に 10 回取ると：9 Hz の揺れの点と、1 Hz の揺れの点が一致する（折り返し）")
assert 25 > 2 * f and not (10 > 2 * f)
print("条件：取る回数 > 2 × 9 Hz = 18 回。10 回は足りず、25 回は足りる")

fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.2), sharex=True)
for ax, ts, title in [(axes[0], ts_slow, "1 秒に 10 回：遅い揺れのふりをする"), (axes[1], ts_fast, "1 秒に 25 回：もとの速い揺れが見える")]:
    ax.plot(t, np.sin(2 * np.pi * f * t), color="#ccc", lw=1, label="もとの 9 Hz の揺れ")
    ax.plot(ts, np.sin(2 * np.pi * f * ts), "o", color="#c0392b", label="取った点")
    if ts is ts_slow:
        ax.plot(t, -np.sin(2 * np.pi * t), "--", color="#2b7bb9", label="点を結ぶと見える 1 Hz の揺れ")
    ax.set_title(title); ax.legend(loc="upper right", fontsize=8)
axes[1].set_xlabel("時刻（秒）")
fig.tight_layout()
save(fig, "jt_py08_sampling_aliasing.jpg")
