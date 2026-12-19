# 鞍点ノード分岐：dx/dt = r + x^2
# 止まる場所（平衡点）を求め、谷（安定）か山（不安定）かを判定する
import numpy as np

def equilibria(r):
    """dx/dt = r + x^2 = 0 を満たす x の一覧"""
    if r < 0:
        s = np.sqrt(-r)
        return [-s, s]
    if r == 0:
        return [0.0]
    return []

def kind(x):
    """f(x) = r + x^2 の傾き f'(x) = 2x の符号で、谷か山かを決める"""
    slope = 2 * x
    if slope < 0:
        return "谷（安定）"
    if slope > 0:
        return "山（不安定）"
    return "谷と山が重なった点（分岐の点）"

for r in [-1.0, -0.25, 0.0, 0.25]:
    eq = equilibria(r)
    if not eq:
        print(f"r = {r:+.2f}: 止まる場所はない")
    for x in eq:
        print(f"r = {r:+.2f}: x = {x:+.3f}  {kind(x)}")

assert equilibria(-0.25) == [-0.5, 0.5]
assert equilibria(0.25) == []
