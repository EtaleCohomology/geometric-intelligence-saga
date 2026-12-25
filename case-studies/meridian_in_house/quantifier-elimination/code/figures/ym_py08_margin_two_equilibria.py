# -*- coding: utf-8 -*-
"""
『量化子の消去』補助資料02 第2節の図：同じ規制で費用が３円上がっても、市場の均衡によって利益の減り方が違う（本文の第2章の数）。

動かし方：python ym_py08_margin_two_equilibria.py
同じフォルダに ym_SM03_margin_two_equilibria.jpg を書き出す。
"""
import io, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
cases=[('値下げの競争が続く状態\n（価格 100 円）',100),('各社が価格を保つ状態\n（価格 120 円）',120)]
fig,ax=plt.subplots(figsize=(12,6),dpi=120)
w=0.35
for i,(lab,P) in enumerate(cases):
    before=P-95; after=P-98; cut=(before-after)/before
    ax.bar(i-w/2,before,w,color='#9fb7cc'); ax.bar(i+w/2,after,w,color='#0a7fa8')
    ax.text(i-w/2,before+0.5,f'{before} 円',ha='center',fontsize=14); ax.text(i+w/2,after+0.5,f'{after} 円',ha='center',fontsize=14)
    ax.text(i,max(before,after)+3.5,f'{cut:.0%} 減る',ha='center',fontsize=18,color='#e0661b',fontweight='bold')
ax.set_xticks([0,1]); ax.set_xticklabels([c[0] for c in cases],fontsize=14)
ax.set_ylabel('製品１個あたりの利益（円）',fontsize=14); ax.set_ylim(0,32)
ax.legend(['規制の前（費用 95 円）','規制の後（費用 98 円）'],fontsize=13,loc='upper left')
ax.set_title('同じ３円の費用の上がり方でも、市場の均衡で利益の減り方が違う',fontsize=17)
fig.tight_layout(); buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor='white'); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('ym_SM03_margin_two_equilibria.jpg',quality=95)
