# -*- coding: utf-8 -*-
"""
『量化子の消去』補助資料02 第10節の図：正規分布と、すそが重い分布（自由度３の t 分布）の、大きな変化が起きる確率の比べ方。

動かし方：python ym_py10_heavy_tail.py
同じフォルダに ym_SM05_heavy_tail.jpg を書き出す。scipy が必要。
"""
import io, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy import stats
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
k=np.linspace(1,10,200); s=np.sqrt(3)  # t(3) の標準偏差は √3
pn=2*stats.norm.sf(k); pt=2*stats.t.sf(k*s,3)
fig,ax=plt.subplots(figsize=(11,6),dpi=120)
ax.semilogy(k,pn,color='#0a7fa8',lw=3,label='正規分布')
ax.semilogy(k,pt,color='#e0661b',lw=3,label='すそが重い分布（自由度３の t 分布）')
for kk in (3,5,10):
    ax.plot(kk,2*stats.norm.sf(kk),'o',color='#0a7fa8'); ax.plot(kk,2*stats.t.sf(kk*s,3),'o',color='#e0661b')
ax.set_xlabel('変化の大きさ（標準偏差の何倍か）',fontsize=15); ax.set_ylabel('その大きさを超える確率（対数の目盛り）',fontsize=14)
ax.set_title('大きな変化ほど、２つの分布の差が開く',fontsize=17); ax.legend(fontsize=13); fig.tight_layout()
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor='white'); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('ym_SM05_heavy_tail.jpg',quality=95)
