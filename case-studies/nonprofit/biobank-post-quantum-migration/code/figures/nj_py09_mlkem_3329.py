"""『二次元の影』第8章：ML-KEM の素数 3329 と、X²⁵⁶ + 1 の分け方。

3329 は素数で、3328 = 256 × 13。17 は 3329 で割った余りの世界で、256 乗して初めて１になる。
17¹²⁸ ≡ 3328 ≡ −1。3328 は 512 で割り切れないので、512 乗して初めて１になる数はない。
だから X²⁵⁶ + 1 は、１次式 256 個までは分けられず、X² − ζ の形の２次式 128 個に分かれる。
"""
import matplotlib.pyplot as plt
import numpy as np
from jpfont import setup, save

setup()
q = 3329
assert all(q % d for d in range(2, int(q ** 0.5) + 1))
assert (q - 1) % 256 == 0 and (q - 1) // 256 == 13 and (q - 1) % 512 == 256
order = next(k for k in range(1, q) if pow(17, k, q) == 1)
assert order == 256 and pow(17, 128, q) == q - 1
print("3329 − 1 =", q - 1, "= 256 ×", (q - 1) // 256, "、512 で割ると余り", (q - 1) % 512)
print("17 が初めて１になる累乗：", order, "、17^128 mod 3329 =", pow(17, 128, q))

# X²⁵⁶ + 1 = Π (X² − ζ)、ζ は ζ¹²⁸ = −1 となる 128 個の数（17 の奇数乗）
zetas = sorted(pow(17, 2 * i + 1, q) for i in range(128))
assert len(set(zetas)) == 128 and all(pow(z, 128, q) == q - 1 for z in zetas)
# 128 個の２次式を掛け合わせて、X²⁵⁶ + 1 に戻ることを確認する（Y = X² とおけば Y¹²⁸ + 1 = Π (Y − ζ)）
poly = np.array([1], dtype=object)
for z in zetas:
    poly = np.convolve(poly, np.array([1, -z], dtype=object)) % q
expect = np.zeros(129, dtype=object); expect[0] = 1; expect[-1] = 1
assert (poly == expect).all()
print("128 個の X² − ζ の積が X²⁵⁶ + 1 に一致した")
# ζ はどれも平方数ではない（だから X² − ζ はそれ以上分けられない）
assert all(pow(z, (q - 1) // 2, q) == q - 1 for z in zetas)
print("128 個の ζ は、どれも２乗の数ではない → ２次式で止まる")

fig, ax = plt.subplots(figsize=(5.4, 5.4))
ang = [2 * np.pi * k / 256 for k in range(256)]
vals = [pow(17, k, q) for k in range(256)]
ax.scatter(np.cos(ang), np.sin(ang), s=6, color="#bbb")
for k in (0, 64, 128, 192):
    ax.scatter(np.cos(ang[k]), np.sin(ang[k]), s=40, color="#c0392b")
    ax.text(1.2 * np.cos(ang[k]), 1.2 * np.sin(ang[k]), f"{k} 乗\n{vals[k]}", ha="center", va="center", fontsize=8)
ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
ax.set_title("17 の累乗は 256 歩で一回り（3329 で割った余り）\n128 歩目で 3328、つまり −１", fontsize=10)
save(fig, "nj_py09_mlkem_3329.jpg")
