"""
β を大きくすると、潜在空間の軸に意味は宿るのか？ ── 少しのラベルで β-VAE の軸に人間の言葉の名前を付ける実験（JAX）

使い方：
  python gi_beta_vae_labels_jax.py            # すべての実験
  python gi_beta_vae_labels_jax.py unsup      # 実験1：ラベルなしで、β を変える（乱数の種を5通り）
  python gi_beta_vae_labels_jax.py naming     # 実験2：20件のラベルで、軸に名前を付ける（あとから対応づける）
  python gi_beta_vae_labels_jax.py semi       # 実験3：20件のラベルを、学習の中に組み込む
  python gi_beta_vae_labels_jax.py human      # 実験4：人間のラベルが、データを作った要因と重ならないとき
  python gi_beta_vae_labels_jax.py geometry   # 実験5：β と、復元・使われない軸・定規（最小特異値）

架空のデータ：ふつうの VAE の記事と同じ。意味のある4つの要因 y（0〜1）と、意味のない2つの要因 h から、30個の指標 x を作る。
潜在空間は8次元。数値はすべて架空のもの。

β の決め方：ふつうの VAE の記事の損失（復元の誤差の2乗和 ＋ 0.01 × KL）を β = 1 とし、KL の重みを β 倍する。
"""
import sys
import jax, jax.numpy as jnp
import optax

N, D, Z, E = 3000, 30, 8, 4
TE = slice(200, N)                     # ラベルを使っていない2,800件で確かめる（ラベルは先頭の事例にだけ付ける）
KAPPA = 0.01                           # ふつうの VAE の記事の KL の重み（β = 1 にあたる）
BETAS = (1, 4, 16, 64)

# ---------- 架空のデータ（ふつうの VAE の記事と同じ） ----------
def make_data(key):
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    y = jax.random.uniform(k1, (N, 4)); h = jax.random.normal(k2, (N, 2))
    A = jax.random.normal(k3, (6, 40)) * 0.8; B = jax.random.normal(k4, (40, D)) * 0.3
    x = jnp.tanh(jnp.concatenate([y * 2 - 1, h * 0.5], 1) @ A) @ B + 0.02 * jax.random.normal(k5, (N, D))
    return x, y

def human_labels(y):
    """人間が決めた意味のラベル：データを作った要因と、一部が重ならない（要因1と要因2を混ぜたもの）"""
    return jnp.stack([(y[:, 0] + y[:, 1]) / 2, (y[:, 0] - y[:, 1]) / 2 + 0.5, y[:, 2], y[:, 3]], 1)

# ---------- β-VAE ----------
def mlp_init(key, sizes):
    ps = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        key, k = jax.random.split(key); ps.append((jax.random.normal(k, (a, b)) / jnp.sqrt(a), jnp.zeros(b)))
    return ps

def mlp(ps, x):
    for W, c in ps[:-1]: x = jnp.tanh(x @ W + c)
    W, c = ps[-1]; return x @ W + c

def train(x, beta, lab=None, n_lab=0, seed=2, steps=4000, gamma=20.0):
    """損失 = 復元の誤差 + β × 0.01 × KL ( + γ × 半教師つきの項 )
       半教師つきの項：ラベルの付いた n_lab 件で、最初の4つの軸（シグモイドで0〜1にする）とラベルの差の2乗"""
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    p = {"enc": mlp_init(k1, [D, 64, 2 * Z]), "dec": mlp_init(k2, [Z, 64, D])}
    def loss(pp, key):
        out = mlp(pp["enc"], x); mu, lv = out[:, :Z], out[:, Z:]
        z = mu + jnp.exp(0.5 * lv) * jax.random.normal(key, mu.shape)
        rec = jnp.mean(jnp.sum((mlp(pp["dec"], z) - x) ** 2, 1))
        kl = jnp.mean(-0.5 * jnp.sum(1 + lv - mu ** 2 - jnp.exp(lv), 1))
        sup = jnp.mean(jnp.sum((jax.nn.sigmoid(mu[:n_lab, :E]) - lab[:n_lab]) ** 2, 1)) if n_lab > 0 else 0.0
        return rec + beta * KAPPA * kl + gamma * sup
    opt = optax.adam(3e-3); st = opt.init(p)
    @jax.jit
    def step(p, st, key):
        g = jax.grad(loss)(p, key); u, st = opt.update(g, st); return optax.apply_updates(p, u), st
    key = jax.random.PRNGKey(seed + 100)
    for _ in range(steps):
        key, k = jax.random.split(key); p, st = step(p, st, k)
    return p

def encode(p, x):
    out = mlp(p["enc"], x); return out[:, :Z], out[:, Z:]

# ---------- 測り方 ----------
def r2(pred, t):
    return float(1 - jnp.sum((pred - t) ** 2) / jnp.sum((t - t.mean()) ** 2))

def poly_fit_predict(xtr, ttr, xte, deg=3):
    """1本の軸だけから、3次までの多項式で要因を言い当てる（軸の向きや、ゆるい曲がりは許す）"""
    P = lambda v: jnp.stack([v ** d for d in range(deg + 1)], 1)
    c = jnp.linalg.lstsq(P(xtr), ttr)[0]; return P(xte) @ c

def quad(X):
    i, j = jnp.triu_indices(X.shape[1]); return jnp.concatenate([X, X[:, i] * X[:, j], jnp.ones((X.shape[0], 1))], 1)

def info_r2(mu, t):
    """情報量：8つの軸の全体（2次の項まで）で、要因 k を言い当てる割合（平均）"""
    Q = quad(mu); return sum(r2(Q @ jnp.linalg.lstsq(Q, t[:, k])[0], t[:, k]) for k in range(E)) / E

def best_axis_r2(mu, t):
    """並び（答えを知っている採点）：要因 k ごとに、いちばんよく言い当てる1本の軸の決定係数（平均）"""
    return sum(max(r2(poly_fit_predict(mu[:, a], t[:, k], mu[:, a]), t[:, k]) for a in range(Z)) for k in range(E)) / E

def name_axes(mu, t, n_lab):
    """名前付け：ラベルの付いた n_lab 件だけで、要因 k にいちばん合う軸を選び、その軸に要因 k の名前を付ける。
       名前を付けた軸だけで、ラベルのない2,800件の要因 k を言い当てる"""
    scores, names = [], []
    for k in range(E):
        fits = [r2(poly_fit_predict(mu[:n_lab, a], t[:n_lab, k], mu[:n_lab, a]), t[:n_lab, k]) for a in range(Z)]
        a = max(range(Z), key=lambda i: fits[i]); names.append(a)
        scores.append(r2(poly_fit_predict(mu[:n_lab, a], t[:n_lab, k], mu[TE, a]), t[TE, k]))
    return sum(scores) / E, names

def fixed_axis_r2(mu, t):
    """半教師つきで学習したとき：最初の4つの軸 k が、要因 k を言い当てる割合（平均）"""
    ze = jax.nn.sigmoid(mu[:, :E])
    return sum(r2(poly_fit_predict(ze[:, k], t[:, k], ze[:, k], deg=1), t[:, k]) for k in range(E)) / E

def recon_err(p, x):
    mu, _ = encode(p, x); return float(jnp.mean(jnp.sum((mlp(p["dec"], mu) - x) ** 2, 1)))

def kl_per_axis(p, x):
    mu, lv = encode(p, x); return jnp.mean(-0.5 * (1 + lv - mu ** 2 - jnp.exp(lv)), 0)

def decoder_sv(p, x, n=200):
    """定規：潜在空間の点で、復号器のヤコビ行列の特異値（データの世界で、何倍に伸び縮みするか）"""
    mu, _ = encode(p, x[:n]); J = jax.vmap(jax.jacfwd(lambda z: mlp(p["dec"], z)))(mu)   # (n, 30, 8)
    return jax.vmap(lambda A: jnp.linalg.svd(A, compute_uv=False))(J)                     # (n, 8)

def mean_sd(v):
    m = sum(v) / len(v); return m, (sum((a - m) ** 2 for a in v) / (len(v) - 1)) ** 0.5

# ---------- 実験 ----------
SEEDS = (2, 3, 4, 5, 6)
_cache = {}
def model(beta, seed, x):
    k = (beta, seed)
    if k not in _cache: _cache[k] = train(x, beta, seed=seed)
    return _cache[k]

def exp_unsup(x, y):
    print("=== 実験1：ラベルなしで、β を変える（乱数の種を5通り。採点には答えを使う） ===")
    for b in BETAS:
        al, inf = [], []
        for s in SEEDS:
            mu, _ = encode(model(b, s, x), x)
            al.append(best_axis_r2(mu[TE], y[TE])); inf.append(info_r2(mu[TE], y[TE]))
        (m, sd), (mi, sdi) = mean_sd(al), mean_sd(inf)
        print(f"β = {b:>2}：情報量 {mi:.3f}（標準偏差 {sdi:.3f}）／ 並び {m:.3f}（標準偏差 {sd:.3f}）"
              f"／ 種ごとの並び [{', '.join(f'{a:.2f}' for a in al)}]")
    print("→ 並びは、乱数の種でも揺れる。β を上げると並びがどう変わるかを見る")

def exp_naming(x, y, n_lab=20):
    print(f"=== 実験2：{n_lab}件のラベルで、β-VAE の軸に名前を付ける（あとから対応づける。乱数の種を5通り） ===")
    for b in BETAS:
        sc, dup = [], 0
        for s in SEEDS:
            mu, _ = encode(model(b, s, x), x)
            v, names = name_axes(mu, y, n_lab); sc.append(v); dup += int(len(set(names)) < E)
        m, sd = mean_sd(sc)
        print(f"β = {b:>2}：名前を付けた軸で言い当てる割合 {m:.3f}（標準偏差 {sd:.3f}）"
              f"／ 2つの要因に同じ軸が選ばれた種の数 {dup}/5")
    print("→ 名前を付けるだけでうまくいくかは、軸がもともと要因ごとに分かれているかで決まる")

def exp_semi(x, y, n_lab=20, seeds=(2, 3, 4)):
    print(f"=== 実験3：{n_lab}件のラベルを、学習の中に組み込む（半教師つき。乱数の種を3通り） ===")
    for b in BETAS:
        al, rc = [], []
        for s in seeds:
            p = train(x, b, lab=y, n_lab=n_lab, seed=s); mu, _ = encode(p, x)
            al.append(fixed_axis_r2(mu[TE], y[TE])); rc.append(recon_err(p, x[TE]))
        (m, sd), (r, _) = mean_sd(al), mean_sd(rc)
        print(f"β = {b:>2}：最初の4つの軸の並び {m:.3f}（標準偏差 {sd:.3f}）／ 復元の誤差 {r:.4f}")
    print("→ ラベルを学習に組み込むと、β の値にかかわらず、並びは高くなる")

def exp_human(x, y, n_lab=20, seeds=(2, 3, 4)):
    print(f"=== 実験4：人間のラベルが、データを作った要因と重ならないとき（ラベル{n_lab}件） ===")
    print("人間のラベル：(要因1 + 要因2)/2、(要因1 − 要因2)/2 + 0.5、要因3、要因4")
    hl = human_labels(y)
    for b in BETAS:
        nm, sm = [], []
        for s in SEEDS:
            mu, _ = encode(model(b, s, x), x)
            v, _ = name_axes(mu, hl, n_lab); nm.append(v)
        for s in seeds:
            p = train(x, b, lab=hl, n_lab=n_lab, seed=s); mu, _ = encode(p, x)
            sm.append(fixed_axis_r2(mu[TE], hl[TE]))
        (m1, s1), (m2, s2) = mean_sd(nm), mean_sd(sm)
        print(f"β = {b:>2}：あとから名前を付ける {m1:.3f}（標準偏差 {s1:.3f}）／ 学習に組み込む {m2:.3f}（標準偏差 {s2:.3f}）")
    print("→ 人間のラベルが、軸の分かれ方と重ならないと、あとから名前を付けるだけでは足りない")

def exp_geometry(x, y):
    print("=== 実験5：β と、復元・使われない軸・定規（乱数の種を5通り） ===")
    for b in BETAS:
        rc, act, svall, svact = [], [], [], []
        for s in SEEDS:
            p = model(b, s, x); rc.append(recon_err(p, x[TE]))
            kl = kl_per_axis(p, x); used = kl > 0.05; act.append(int(jnp.sum(used)))
            sv = decoder_sv(p, x)                                    # (n, 8)：大きい順
            svall.append(float(jnp.median(sv[:, -1])))              # 8本すべての軸での最小特異値
            mu, _ = encode(p, x[:200])
            J = jax.vmap(jax.jacfwd(lambda z: mlp(p["dec"], z)))(mu)[:, :, used]
            svact.append(float(jnp.median(jax.vmap(lambda A: jnp.linalg.svd(A, compute_uv=False)[-1])(J))))
        f = lambda v: f"{mean_sd(v)[0]:.4f}"
        print(f"β = {b:>2}：復元の誤差 {f(rc)} ／ 使われている軸の数 {sum(act)/5:.1f}（種ごと {act}）"
              f"／ 最小特異値：8本すべて {f(svall)}、使われている軸だけ {f(svact)}")
    print("→ β を上げると、使われない軸が増え、その向きでは定規が0に近づく（地図がつぶれる）")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    x, y = make_data(jax.random.PRNGKey(0))
    if which in ("unsup", "all"): exp_unsup(x, y)
    if which in ("naming", "all"): exp_naming(x, y)
    if which in ("semi", "all"): exp_semi(x, y)
    if which in ("human", "all"): exp_human(x, y)
    if which in ("geometry", "all"): exp_geometry(x, y)
