# -*- coding: utf-8 -*-
"""
『量化子の消去』の図：２本の線を並べて走らせ、結果を突き合わせる（第6章）。経営環境多様体のパイプラインと、均衡の不等式の点検の流れ図

動かし方：python ym_py04_two_lines.py
同じフォルダに JPEG の画像を書き出す。日本語の表示には Noto Sans CJK のフォントが必要。
"""
import io, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
BG='#dfe3e8';T='#1b2a3a';D='#5b6b7a';L='#0a7fa8';OR='#e0661b';BL='#2f6fd6';AC='#c98200'
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,16); ax.set_ylim(0,9); ax.axis('off')
ax.text(0.6,8.3,'２本の線を並べて走らせ、結果を突き合わせる',fontsize=28,fontweight='bold',color=T)
def box(x,y,w,h,t,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08,rounding_size=0.2',fc='white',ec=c,lw=3))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=17,color=T)
def arr(x1,y1,x2,y2,c):
    ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='->',color=c,lw=3))
y1,y2=6.0,2.6
ax.text(0.6,y1+1.25,'線１　経営環境多様体のパイプライン（データから形を作る）',fontsize=18,color=L)
box(0.6,y1-0.5,3.0,1.1,'クライアントと\n業界のデータ',L); box(4.4,y1-0.5,3.0,1.1,'経営環境多様体\nの地図',L); box(8.2,y1-0.5,3.0,1.1,'折れ目の候補',L)
arr(3.7,y1,4.3,y1,L); arr(7.5,y1,8.1,y1,L)
ax.text(0.6,y2+1.25,'線２　均衡の不等式の点検（理論と矛盾しないかを確認する）',fontsize=18,color=OR)
box(0.6,y2-0.5,3.0,1.1,'集計の前の明細\n（個人や企業ごと）',OR); box(4.4,y2-0.5,3.0,1.1,'不等式の計算\n（クライアントの環境の中）',OR); box(8.2,y2-0.5,3.0,1.1,'「満たす」か\n「満たさない」か',OR)
arr(3.7,y2,4.3,y2,OR); arr(7.5,y2,8.1,y2,OR)
box(12.3,3.6,3.1,2.4,'突き合わせ\n\n残すか、捨てるか、\n注意を付けるか',AC)
arr(11.3,y1,12.2,5.4,AC); arr(11.3,y2,12.2,4.2,AC)
ax.text(0.6,0.75,'佐藤さんの３つ：　時点（同じ時点のスナップショット）　粒度（明細を捨てない）　場所（計算のほうを動かす）',fontsize=17,color=T)
ax.text(12.35,3.15,'判断の決まりは、まだない',fontsize=15,color=D)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('ym_c06_two_lines.jpg',quality=95)
