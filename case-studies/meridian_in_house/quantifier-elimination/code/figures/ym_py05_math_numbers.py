# -*- coding: utf-8 -*-
"""
『量化子の消去』の本文と補助資料02（数学篇）の数を、すべて計算し直すコード。

動かし方：python ym_py05_math_numbers.py
図は描かない。計算の結果を画面に表示する。scipy が必要。
"""
import itertools
import numpy as np
from fractions import Fraction


def sec1_apple_market():
    print("== 1. リンゴの市場の均衡価格（第3章）")
    for p in (100, 150, 200):
        d = 100 - 0.4 * p
        s = 0.4 * p - 20
        print(f"  価格 {p} 円：買いたい量 {d:.0f} 個、売りたい量 {s:.0f} 個、差 {d - s:+.0f} 個")
    p_star = (100 + 20) / 0.8
    print(f"  つり合う価格 = {p_star:.0f} 円")


def sec2_cubic_fold():
    print("== 2. x^3 - 3x = θ の傾きと折れ目（第2章）")
    for x in (2.0, 1.5, 1.1, 1.01):
        print(f"  x = {x}：dx/dθ = 1/(3x^2-3) = {1 / (3 * x * x - 3):.3g}")
    print("  x = 1：3x^2-3 = 0 なので、傾きは決まらない（折れ目）。そのとき θ = -2")
    for th in (-3.0, 0.0, 1.0, 3.0):
        r = np.roots([1, 0, -3, -th])
        real = sorted(z.real for z in r if abs(z.imag) < 1e-9)
        print(f"  θ = {th:+.0f}：実数の解の数 {len(real)}  {['%.3f' % v for v in real]}")


def sec3_discriminant():
    print("== 3. 量化子の消去の例：判別式（まえがき、第6章）")
    for b, c in ((2, 1), (1, 1), (3, 2)):
        D = b * b - 4 * c
        r = np.roots([1, b, c])
        real = sorted(z.real for z in r if abs(z.imag) < 1e-9)
        print(f"  b={b}, c={c}：b^2-4c = {D}  実数の解 {['%.0f' % v for v in real] or 'なし'}")


def sec4_groebner():
    print("== 4. グレブナー基底の小さな例（第6章）")
    print("  x + y = 3, xy = 2  →  x = 3 - y を代入して y^2 - 3y + 2 = 0")
    ys = sorted(np.roots([1, -3, 2]).real)
    for y in ys:
        print(f"  y = {y:.0f}, x = {3 - y:.0f}, xy = {(3 - y) * y:.0f}")


def sec5_ar1():
    print("== 5. 1次の自己回帰モデルの分散の倍率（第5章）")
    for a in (0.5, 0.9, 0.95, 0.99):
        print(f"  a = {a}：1/(1-a^2) = {1 / (1 - a * a):.3g}")


def sec6_triangle():
    print("== 6. 為替の三角形と一周の点検（第5章）")
    for yen_per_eur in (165, 166):
        loop = Fraction(yen_per_eur) / (Fraction(150) * Fraction(110, 100))
        print(f"  1ユーロ = {yen_per_eur} 円：一周すると {float(loop):.4f} 倍")


def sec7_gluzman():
    print("== 7. Gluzman 氏の安定の点数 Σ = o h K / (I e^(1-K))（第5章、例の値）")
    for o, h, K, I in ((0.6, 0.5, 0.7, 1.2), (0.6, 0.5, 0.7, 2.4), (0.6, 0.5, 0.4, 1.2)):
        S = o * h * K / (I * np.exp(1 - K))
        print(f"  o={o}, h={h}, K={K}, I={I}：Σ = {S:.3f}")


def sec8_cournot():
    print("== 8. 2社のクールノーの競争（第2章、第7章、補助資料02第13節）")
    def eq(a, b, c1, c2):
        q1 = (a - 2 * c1 + c2) / (3 * b)
        q2 = (a - 2 * c2 + c1) / (3 * b)
        return q1, q2, a - b * (q1 + q2)
    for b in (1, 2):
        q1, q2, P = eq(100, b, 10, 10)
        r1, r2, R = eq(100, b, 11, 10)
        print(f"  b={b}：c1=10 で q1={q1:.2f}, q2={q2:.2f}, P={P:.2f} / c1=11 で q1={r1:.2f}, q2={r2:.2f}, P={R:.2f}")
        print(f"        変化 q1 {r1 - q1:+.2f}, q2 {r2 - q2:+.2f}（1/(3b) = {1 / (3 * b):.2f}）, P {R - P:+.2f}")


def sec9_carvajal():
    print("== 9. Carvajal たちの検定の例（第7章）")
    # 例1：λ = 1（1万個につき1円）
    obs = [(100, 30, 10), (110, 35, 15)]
    for t, (P, a, bq) in enumerate(obs, 1):
        print(f"  例1 観測{t}：A の限界費用 {P - a} 円、B の限界費用 {P - bq} 円")
    # 例2：λ1, λ2 >= 0 で、A の MC は下がり（生産量が減った）、B の MC は上がる（生産量が増えた）ものを探す
    found = False
    for l1, l2 in itertools.product(np.linspace(0, 10, 1001), repeat=2):
        mcA1, mcA2 = 100 - 30 * l1, 90 - 20 * l2
        mcB1, mcB2 = 100 - 10 * l1, 90 - 20 * l2
        if mcA2 <= mcA1 + 1e-12 and mcB2 >= mcB1 - 1e-12:
            found = True
            break
    print(f"  例2：条件を満たす値下がりの強さの組 {'あり' if found else 'なし（クールノーの競争と矛盾）'}")
    print("        B の条件から λ1 >= 1 + 2λ2、A の条件から λ1 <= (1 + 2λ2)/3。λ2 >= 0 では両立しない")


def sec10_global_game():
    print("== 10. グローバル・ゲームの例の値（第7章）")
    print("  外貨準備高が 20 より小さい：必ず売る / 80 より大きい：必ず売らない")
    print("  下からの連鎖と上からの連鎖が、例では 50 でぶつかる（説明のための値）")




def sec11_more():
    print("== 11. 補助資料02のそのほかの計算例")
    for P in (100, 120):
        b, a = P - 95, P - 98
        print(f"  価格 {P} 円：利益 {b} 円 → {a} 円、{(b - a) / b:.0%} 減る")
    import math
    for rho in (0.9, 0.5, 0.0, -0.5):
        print(f"  相関 {rho}：距離 √(2(1-ρ)) = {math.sqrt(2 * (1 - rho)):.3f}")
    from scipy import stats
    for k in (3, 5, 10):
        pn = 2 * stats.norm.sf(k); pt = 2 * stats.t.sf(k * math.sqrt(3), 3)
        print(f"  標準偏差の {k} 倍を超える確率：正規 {pn:.3g}、t(3) {pt:.3g}")
    for lam in (0, 1, 3, 10):
        p = math.exp(lam) / (math.exp(lam) + 1)
        print(f"  量子応答：λ = {lam} で手 A の確率 {p:.6f}")
    A = np.array([[0.9, 0.2], [0.0, 0.5]])
    print("  行列の固有値", np.linalg.eigvals(A))
    z = np.array([0.0, 1.0])
    for t in range(5):
        print(f"    {t} 期目 u = {z[0]:.3f}, v = {z[1]:.3f}"); z = A @ z
    for K in (0.2, 0.5, 0.8, 1.0):
        print(f"  K = {K}：分子の K から来る割合 1/(1+K) = {1 / (1 + K):.0%}")
    # 顕示選好の弱公理の例
    for name, obs in (("矛盾しない例", [((1, 2), (2, 1)), ((2, 1), (1, 2))]),
                      ("矛盾する例", [((1, 1), (3, 1)), ((1, 2), (1, 2))])):
        (p1, x1), (p2, x2) = obs
        c = lambda p, x: p[0] * x[0] + p[1] * x[1]
        r12 = c(p1, x2) <= c(p1, x1); r21 = c(p2, x1) <= c(p2, x2)
        print(f"  {name}：1回目に2回目が買えた {r12}、2回目に1回目が買えた {r21}、弱公理に反する {r12 and r21}")
    op_n = 80
    op_d = 80 - (600 - 600 * 0.8) + (300 - 300 * 0.8)    # ドルが円に対して２割安くなる
    op_y = 80 - (600 - 600 / 1.2) + (300 - 300 / 1.2)    # 円がドルに対して２割高くなる
    for name, op in (("ふだん", op_n), ("ドルが２割安くなる", op_d), ("円が２割高くなる", op_y)):
        ni = op * 0.7; cash = 120 + ni + 40 - 60 - 30 - 20
        print(f"  ストレステスト（{name}）：営業利益 {op:.0f}、当期の利益 {ni:.0f}、期末の現金 {cash:.0f}、約束の50億円との差 {cash - 50:.0f}")
    print("  クールノー：c1 を 10 から 25 に上げると", (100 - 2 * 10 + 10) / 3, "→", (100 - 2 * 25 + 10) / 3, "（q1）、",
          (100 - 2 * 10 + 10) / 3, "→", (100 - 2 * 10 + 25) / 3, "（q2）")


if __name__ == "__main__":
    for f in (sec1_apple_market, sec2_cubic_fold, sec3_discriminant, sec4_groebner, sec5_ar1,
              sec6_triangle, sec7_gluzman, sec8_cournot, sec9_carvajal, sec10_global_game, sec11_more):
        f()
