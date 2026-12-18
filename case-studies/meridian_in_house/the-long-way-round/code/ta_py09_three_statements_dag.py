# -*- coding: utf-8 -*-
"""第6章「夕方の案内」：財務３表の依存関係のグラフ。利息を期末の残高で計算すると輪ができ、期首の残高で計算すると輪が切れる。"""

def find_cycle(edges):
    graph = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, [])
    state, stack = {}, []
    def dfs(u):
        state[u] = 1; stack.append(u)
        for v in graph[u]:
            if state.get(v) == 1:
                return stack[stack.index(v):] + [v]
            if state.get(v) is None:
                c = dfs(v)
                if c: return c
        state[u] = 2; stack.pop(); return None
    for u in graph:
        if state.get(u) is None:
            c = dfs(u)
            if c: return c
    return None

base = [("売上", "営業利益"), ("営業利益", "税引前利益"), ("利息", "税引前利益"),
        ("税引前利益", "当期の利益"), ("当期の利益", "利益剰余金"), ("当期の利益", "営業キャッシュフロー"),
        ("営業キャッシュフロー", "期末の現金"), ("期末の現金", "期末の借入の残高")]

same_period = base + [("期末の借入の残高", "利息")]      # 利息を期末の残高で計算する
opening = base + [("期首の借入の残高", "利息")]          # 利息を期首（前の期末）の残高で計算する

c = find_cycle(same_period)
print("期末の残高で利息を計算:", "輪がある → " + " → ".join(c) if c else "輪はない（DAG）")
c = find_cycle(opening)
print("期首の残高で利息を計算:", "輪がある" if c else "輪はない（DAG）。前の期から今の期へ、矢印が一方向に流れる")
