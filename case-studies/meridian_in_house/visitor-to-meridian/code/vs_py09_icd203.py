# -*- coding: utf-8 -*-
"""第4章、第5章：ICD 203 の７つの段階の言葉と、確信度を分けて書く。

確率から言葉を選び、確信度とその根拠を別の文にして、報告の１行を作る。
ICD 203 は確信度の段階を定めていない。高い・中程度・低いの３つは、慣行の書き方である。
"""
SCALE = [(0.01, 0.05, "ほとんど可能性がない（almost no chance）"),
         (0.05, 0.20, "可能性が非常に低い（very unlikely）"),
         (0.20, 0.45, "可能性が低い（unlikely）"),
         (0.45, 0.55, "ほぼ五分五分（roughly even chance）"),
         (0.55, 0.80, "可能性が高い（likely）"),
         (0.80, 0.95, "可能性が非常に高い（very likely）"),
         (0.95, 0.99, "ほぼ確実（almost certain）")]

def words(p):
    for lo, hi, w in SCALE:
        if lo <= p <= hi:
            return w, f"{lo*100:02.0f}〜{hi*100:02.0f}％"
    return "範囲の外", ""

def report(event, p, confidence, basis):
    w, rng = words(p)
    return f"{event}{w.split('（')[0]}（{rng}）。確信度は{confidence}。根拠：{basis}"

print(report("反映日数は約14〜45日になる", 0.7, "低い", "アンナさんの会社の推計で、実際に測っていないため"))
for p in [0.03, 0.15, 0.35, 0.5, 0.7, 0.9, 0.97]:
    print(p, "→", words(p)[0])
