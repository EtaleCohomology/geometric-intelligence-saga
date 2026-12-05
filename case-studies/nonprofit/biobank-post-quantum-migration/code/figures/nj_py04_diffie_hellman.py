"""『二次元の影』第4章：23 で割った余りの世界での、ディフィーとヘルマンの方法（小さな数の例）。

公開：23 と 5。ボブの秘密 15、アリスの秘密 6。
5^15 mod 23 = 19、5^6 mod 23 = 8。19^6 mod 23 = 8^15 mod 23 = 2。
"""
import matplotlib.pyplot as plt
from jpfont import setup, save

setup()
p, g, a_secret, b_secret = 23, 5, 6, 15
A, B = pow(g, a_secret, p), pow(g, b_secret, p)
assert (A, B) == (8, 19)
assert pow(B, a_secret, p) == pow(A, b_secret, p) == 2
powers = [pow(g, k, p) for k in range(1, 23)]
print("5 の累乗を 23 で割った余り：", powers)
assert powers[:6] == [5, 2, 10, 4, 20, 8]
assert len(set(powers)) == 22  # ５は、０以外の 22 個の数をすべて回る
print("公開される数：", A, B, " 共有の鍵：", pow(B, a_secret, p))

fig, ax = plt.subplots(figsize=(7.6, 3.8))
ax.plot(range(1, 23), powers, "o-", color="#2b7bb9")
ax.scatter([6, 15], [8, 19], s=160, facecolors="none", edgecolors="#c0392b", lw=2, zorder=3)
ax.text(6, 9.5, "アリス：6 乗 → 8", ha="center", color="#c0392b", fontsize=9)
ax.text(15, 20.5, "ボブ：15 乗 → 19", ha="center", color="#c0392b", fontsize=9)
ax.set_xticks(range(1, 23))
ax.set_xlabel("何乗したか（秘密の数）")
ax.set_ylabel("5 の累乗を 23 で割った余り")
ax.set_title("累乗の答えは飛び飛びに散らばる：答えから何乗かを当てるのが離散対数問題")
save(fig, "nj_py04_diffie_hellman.jpg")
