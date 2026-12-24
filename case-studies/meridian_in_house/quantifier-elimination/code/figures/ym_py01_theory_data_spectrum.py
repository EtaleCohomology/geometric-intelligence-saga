# -*- coding: utf-8 -*-
"""
『量化子の消去』の図：理論とデータのあいだ（第1章）。均衡多様体から経営環境多様体まで、モデルを理論とデータのどちらから作るかで並べた図

動かし方：python ym_py01_theory_data_spectrum.py
同じフォルダに JPEG の画像を書き出す。日本語の表示には Noto Sans CJK のフォントが必要。
"""
import io, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
BG='#dfe3e8';T='#1b2a3a';D='#5b6b7a';L='#0a7fa8';OR='#e0661b';BL='#2f6fd6';AC='#c98200'
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,16); ax.set_ylim(0,9); ax.axis('off')
ax.text(8,8.3,'理論とデータのあいだ',ha='center',fontsize=32,fontweight='bold',color=T)
ax.text(8,7.6,'どこから出発して、何を重視してモデルを作るか',ha='center',fontsize=19,color=D)
ax.add_patch(FancyArrowPatch((0.6,5.6),(15.4,5.6),arrowstyle='<|-|>',mutation_scale=30,lw=4,color=L))
ax.text(0.6,6.15,'理論',fontsize=24,fontweight='bold',color=OR,ha='left')
ax.text(15.4,6.15,'データ',fontsize=24,fontweight='bold',color=BL,ha='right')
items=[(1.9,'均衡多様体','ドブリュー、バラスコ\n好みと技術の式から\n計算で形が決まる',OR),
       (5.0,'DSGE モデル','人々と企業の行動を\n理論から導く\n（動学的確率的一般均衡）',OR),
       (8.0,'Q-JEM','ハイブリッド型\n長い目では理論、\n短い期間はデータ',AC),
       (11.0,'伝統的な\nマクロ計量モデル','式の形を決め、\n係数を過去のデータ\nから推定する',BL),
       (14.1,'経営環境多様体','メリディアン社\nデータから\n形を推計する',BL)]
for x,h,b,c in items:
    ax.plot([x],[5.6],'o',ms=16,color=c,zorder=3)
    ax.add_patch(FancyBboxPatch((x-1.45,1.2),2.9,3.6,boxstyle='round,pad=0.02,rounding_size=0.2',fc='#eef1f4',ec=c,lw=2.5))
    ax.text(x,4.15,h,ha='center',va='center',fontsize=19,fontweight='bold',color=c,linespacing=1.2)
    ax.text(x,2.75,b,ha='center',va='center',fontsize=16,color=T,linespacing=1.5)
ax.text(8,0.55,'長谷部さんは、左の端の均衡多様体を「横に置いておけ」と言った。山口さんと相馬さんは、その間でモデルを作っている',ha='center',fontsize=16,color=D)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('ym_c01_theory_data_spectrum.jpg',quality=95)
