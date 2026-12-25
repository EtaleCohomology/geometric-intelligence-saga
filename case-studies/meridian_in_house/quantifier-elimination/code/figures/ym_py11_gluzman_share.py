# -*- coding: utf-8 -*-
"""
『量化子の消去』補助資料02 第12節の図：両立性 K が下がったときの Σ の下がり方のうち、分子の K から来る割合 1/(1+K)。

動かし方：python ym_py11_gluzman_share.py
同じフォルダに ym_SM06_gluzman_share.jpg を書き出す。
"""
import io, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
K=np.linspace(0.05,1,200); sh=1/(1+K)
fig,ax=plt.subplots(figsize=(10,6),dpi=120)
ax.plot(K,sh*100,color='#0a7fa8',lw=3)
for k in (0.2,0.5,0.8,1.0): ax.plot(k,100/(1+k),'o',color='#e0661b',ms=9); ax.annotate(f'K = {k}：約 {100/(1+k):.0f}％',(k,100/(1+k)),(k-0.12,100/(1+k)+5),fontsize=13)
ax.axhline(50,color='#5b6b7a',ls='--'); ax.set_ylim(40,100)
ax.set_xlabel('両立性 K',fontsize=15); ax.set_ylabel('分子の K から来る割合（％）',fontsize=15)
ax.set_title('Σ の下がり方のうち、分子の K から来る割合は 1/(1 + K)',fontsize=16); fig.tight_layout()
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor='white'); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('ym_SM06_gluzman_share.jpg',quality=95)
