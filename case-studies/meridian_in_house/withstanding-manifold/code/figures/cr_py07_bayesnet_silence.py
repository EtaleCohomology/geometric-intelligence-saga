"""『持ちこたえる多様体』第6章：ベイジアンネットワークで、静かな40分の原因の確からしさを更新する。

原因の候補（どれも、起きた・起きていないの２値）：証明書の期限切れ、保守作業の重なり、攻撃。
手がかり：
  E1 記録の件数が０になった
  E2 中継の仕組みが、手元に「通信できない」というエラーを残していた
  E3 ２時40分に、ためていた記録が一度に届いた
  E4 外部との接続とログインの件数は、いつもどおりだった
確率はすべて練習のための仮の値。攻撃の手口は扱わない。
"""
import itertools
import numpy as np
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()

C = ["証明書の期限切れ", "保守作業の重なり", "攻撃"]
prior = np.array([0.02, 0.05, 0.01])          # 何も手がかりがないときの、各原因の確からしさ（仮）

# 各手がかりが「出る」確率。ノイジー OR：原因ごとの出しやすさ q と、原因がなくても出る確率 leak
q = {
    "E1": [0.95, 0.30, 0.50], "E2": [0.90, 0.20, 0.30],
    "E3": [0.85, 0.30, 0.10],
}
leak = {"E1": 0.001, "E2": 0.01, "E3": 0.001}
# E4（ほかの数はいつもどおり）は、ふだんは 98％ の確率で出る。攻撃のときは、ほかの数も乱れることがあるので半分に下げる


def p_evidence(e, causes):
    if e == "E4":                                # 攻撃があると、いつもどおりでなくなることがある
        return 0.98 * (0.5 if causes[2] else 1.0)
    miss = (1 - leak[e]) * np.prod([1 - q[e][i] for i in range(3) if causes[i]])
    return 1 - miss


def posterior(observed):
    joint = {}
    for causes in itertools.product([0, 1], repeat=3):
        pr = np.prod([prior[i] if causes[i] else 1 - prior[i] for i in range(3)])
        for e in observed:
            pr *= p_evidence(e, causes)
        joint[causes] = pr
    Z = sum(joint.values())
    return np.array([sum(v for k, v in joint.items() if k[i]) / Z for i in range(3)])


steps = [[], ["E1"], ["E1", "E2"], ["E1", "E2", "E3"], ["E1", "E2", "E3", "E4"]]
names = ["手がかりなし", "+ 件数が０", "+ 中継のエラー", "+ ためた記録が到着", "+ ほかの数は平常"]
table = np.array([posterior(s) for s in steps])
for n, row in zip(names, table):
    print(f"{n:14s} " + "  ".join(f"{c} {v:6.1%}" for c, v in zip(C, row)))
assert table[-1][0] > table[-1][2] and table[-1][0] > 0.5

fig, ax = plt.subplots(figsize=(8.5, 4))
for i, (c, col) in enumerate(zip(C, ["#2b6cb0", "#2f855a", "#c53030"])):
    ax.plot(range(len(steps)), table[:, i] * 100, "o-", color=col, label=c)
ax.set_xticks(range(len(steps)), names, fontsize=8.5)
ax.set_ylabel("確からしさ（％）")
ax.set_title("手がかりが増えるたびに、原因ごとの確からしさが動く（仮の確率）", fontsize=10)
ax.legend(fontsize=8.5)
save(fig, "cr_py07_bayesnet_silence.jpg")
