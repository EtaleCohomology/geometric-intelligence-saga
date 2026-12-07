"""
【GI理論】Gluzman 氏の Strategic Manifold を、数学の多様体として確かめる ── 4つの実験（JAX）

使い方：
  python gi_manifold_checks_jax.py exp_factor  # 指数の項 e^(1−K) の幅と、S の K への依存の内訳
  python gi_manifold_checks_jax.py recheck     # 論文の値を、論文の式で計算し直す（ガイア、Venezuela、ハンニバル）
  python gi_manifold_checks_jax.py rank_vs_sv  # 整数の階数と、特異値・実効的な階数。ρ の正規化
  python gi_manifold_checks_jax.py two_uses    # 同じヤコビ行列の2つの使い方（定規と、平衡点の安定性）
  python gi_manifold_checks_jax.py             # すべて

Gluzman 氏の論文の値を使う実験（recheck）は、論文の値の引用であることを明記する。
それ以外の数値は、すべて本稿執筆者が置いた架空の値である。考え方を確かめるための教材である。
"""
import sys
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)


def S(o, I, h, K):
    """Gluzman 氏の安定性の式 S = o h K / (I e^(1−K))（Σ と書く論文もある）"""
    return o * h * K / (I * jnp.exp(1.0 - K))


# ---------------------------------------------------------------- exp_factor
def exp_factor():
    print("=== 指数の項 e^(1−K) は、K が 0〜1 のとき、どれだけ動くか ===")
    for K in [0.0, 0.25, 0.5, 0.75, 1.0]:
        print(f"  K = {K:.2f}：e^(1−K) = {float(jnp.exp(1 - K)):.4f}")
    print(f"  いちばん大きい値 ÷ いちばん小さい値 = {float(jnp.exp(1.0)):.4f}（= e）")
    print()
    print("=== S の K への依存の内訳：log S を K で微分する ===")
    logS = lambda K: jnp.log(S(0.5, 0.5, 0.5, K))
    dlogS = jax.grad(logS)
    for K in [0.1, 0.25, 0.5, 0.75, 1.0]:
        total = float(dlogS(K))
        print(f"  K = {K:.2f}：合計 {total:.4f} ＝ 分子の K の分 {1 / K:.4f} ＋ 指数の項の分 1.0000")
    print("  → 指数の項の分は、K によらず 1。分子の K の分（1/K）は、K が小さいほど大きい")
    print()
    print("=== K を 0.1 から 1.0 に上げると、S は何倍になるか（o, h, I は止める） ===")
    r_all = float(S(0.5, 0.5, 0.5, 1.0) / S(0.5, 0.5, 0.5, 0.1))
    r_num = 1.0 / 0.1
    r_exp = float(jnp.exp(0.9))
    print(f"  合計 {r_all:.2f} 倍 ＝ 分子の K の分 {r_num:.2f} 倍 × 指数の項の分 {r_exp:.2f} 倍")


# ---------------------------------------------------------------- recheck
def recheck():
    print("=== ガイア：o ≈ 1、h → 1、K → 1、I ≫ 1（AI, Entagma ほかの論文の記述）===")
    print("  論文の結論：S_Gaia ≫ 1")
    for I in [2.0, 10.0, 100.0]:
        print(f"  本稿執筆者の検算（I = {I:g} と置いた）：S = {float(S(1.0, I, 1.0, 1.0)):.4f}（= 1/I）")
    print("  → o、h、K が 1 なら S = 1/I。I ≫ 1 なら S ≪ 1")
    print()
    print("=== Venezuela's 2026 Structural Transition の値（論文の値の引用）===")
    o, h, K, I = 0.15, 0.90, 0.10, 0.85
    a, b = 1.8, 1.5
    s = float(S(o, I, h, K))
    c1 = a * float(jnp.exp(h)); c2 = b * I ** 2
    print(f"  論文の値：o = {o}、h = {h}、K = {K}、I = {I}、α = {a}、β = {b}、S ≈ 0.02、C_m ≈ 4.42")
    print(f"  本稿執筆者の検算：S = {s:.4f}")
    print(f"  本稿執筆者の検算：C_m = α e^h + β I^2 = {c1:.2f} + {c2:.2f} = {c1 + c2:.2f}")
    print("  → どちらの値でも、S が 1 よりずっと小さいという結論は変わらない")
    print()
    print("=== h の向き：S は h について、いつも増えるか ===")
    dlogS_dh = jax.grad(lambda h: jnp.log(S(o, I, h, K)))
    for hh in [0.1, 0.5, 0.9]:
        print(f"  h = {hh}：log S の h による微分 = {float(dlogS_dh(hh)):.4f}（= 1/h、いつも正）")
    print()
    print("=== Strategic Manifold 付録A：ハンニバル型の近似 Σ ≈ hK / e^(1−K) ===")
    h, K = 0.9, 0.9
    base = float(h * K / jnp.exp(1 - K))
    print(f"  h = {h}、K = {K} と置いた近似の値：{base:.4f}")
    for o, I in [(0.1, 0.3), (0.2, 0.2), (0.3, 0.1)]:
        print(f"  o = {o}、I = {I}（どちらも「低い」）：式どおりの Σ = {float(S(o, I, h, K)):.4f}（o/I = {o / I:.2f}）")
    print("  → 「o も I も低い」だけでは、o/I が決まらず、Σ も決まらない")


# ---------------------------------------------------------------- rank_vs_sv
def eff_rank(sv):
    p = sv / jnp.sum(sv)
    p = jnp.where(p > 0, p, 1.0)
    return float(jnp.exp(-jnp.sum(jnp.where(sv > 0, p * jnp.log(p), 0.0))))


def rank_vs_sv():
    print("=== 2方向にしか広がっていないデータ（50人 × 4つの次元）に、雑音を足す ===")
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    A = jax.random.normal(k1, (50, 2)) @ jax.random.normal(k2, (2, 4))
    N = jax.random.normal(k3, (50, 4))
    for sigma in [0.0, 0.001, 0.01, 0.1, 1.0]:
        X = A + sigma * N
        sv = jnp.linalg.svd(X, compute_uv=False)
        r = int(jnp.linalg.matrix_rank(X, rtol=1e-12))
        print(f"  雑音の大きさ {sigma:<6}：整数の階数 {r}、特異値 {[round(float(v), 4) for v in sv]}、実効的な階数 {eff_rank(sv):.3f}")
    print("  → 雑音が少しでもあると、整数の階数は 4 に跳ぶ。実効的な階数は、雑音とともに少しずつ変わる")
    print()
    print("=== 共有された現実の指標 ρ の正規化：全員が同じ状態のとき ===")
    for n in [10, 100, 1000]:
        H = jnp.zeros((n, 3))
        D = jnp.linalg.norm(H[:, None, :] - H[None, :, :], axis=-1)
        total = jnp.sum(jnp.exp(-D))
        print(f"  N = {n:<5}：(1/N) Σ = {float(total / n):8.1f}、(1/N²) Σ = {float(total / n ** 2):.1f}")
    print("  → 1/N で割ると、全員が同じでも値が N になる。0〜1 の指標にするには 1/N² で割る")


# ---------------------------------------------------------------- two_uses
def two_uses():
    print("=== 同じヤコビ行列の2つの使い方（本稿執筆者が作った例。論文の式ではない）===")
    print("  速い変数 x（人口の割合）と、遅い変数 y（制度を採る集団の割合）：")
    print("  dx/dt = x(1 − x) − x y、 dy/dt = 0.2 y (1 − y)(x − 0.4)")
    f = lambda v: jnp.array([v[0] * (1 - v[0]) - v[0] * v[1],
                             0.2 * v[1] * (1 - v[1]) * (v[0] - 0.4)])
    eq = jnp.array([0.4, 0.6])
    print(f"  平衡点 (0.4, 0.6) での速さ：{[round(float(a), 12) for a in f(eq)]}（0 なら平衡点）")
    J = jax.jacfwd(f)(eq)
    print(f"  ヤコビ行列 J：{[[round(float(a), 4) for a in row] for row in J]}")
    print()
    print("  使い方1（流れの安定性）：J の固有値")
    ev = jnp.linalg.eigvals(J)
    print(f"    固有値 {[round(float(jnp.real(e)), 4) for e in ev]}（実部がすべて負なら、平衡点は安定）")
    tr, det = float(jnp.trace(J)), float(jnp.linalg.det(J))
    print(f"    手計算：λ² − (対角の和) λ + (行列式) = λ² − ({tr:.4f}) λ + ({det:.4f}) = 0")
    print()
    print("  使い方2（定規）：同じ J を写像の微分の表とみて、G = JᵀJ")
    G = J.T @ J
    print(f"    G = {[[round(float(a), 4) for a in row] for row in G]}")
    print(f"    G の固有値 {[round(float(e), 4) for e in jnp.linalg.eigvalsh(G)]}（いつも 0 以上）")
    print("  → 同じ表でも、固有値で読むと「流れが戻ってくるか」、JᵀJ で読むと「どれだけ伸び縮みするか」")


EXPS = {"exp_factor": exp_factor, "recheck": recheck, "rank_vs_sv": rank_vs_sv, "two_uses": two_uses}

if __name__ == "__main__":
    names = sys.argv[1:] or list(EXPS)
    for n in names:
        EXPS[n]()
        print()
