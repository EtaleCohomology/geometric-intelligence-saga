# -*- coding: utf-8 -*-
"""
『量化子の消去』補助資料02 第4節の図：カスプの２つの条件の平面と、行きと帰りで跳ぶ点が違う履歴。

動かし方：python ym_py07_cusp_hysteresis.py
同じフォルダに ym_SM02_cusp_hysteresis.jpg を書き出す。
"""
import io, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
fig,ax=plt.subplots(1,2,figsize=(14,6),dpi=120)
a=ax[0]; aa=np.linspace(0,4,300); bb=np.sqrt(4*aa**3/27)
a.fill_between(aa,-bb,bb,color='#efe2c8'); a.plot(aa,bb,color='#2f6fd6',lw=2.5); a.plot(aa,-bb,color='#2f6fd6',lw=2.5)
a.text(2.4,0,'均衡が３つ\n（２つの状態がありうる）',fontsize=14,ha='center',va='center')
a.text(0.6,2.6,'均衡が１つ',fontsize=14); a.text(0.6,-2.9,'均衡が１つ',fontsize=14)
a.annotate('境目：4a³ = 27b²',(3,2),(0.3,3.6),fontsize=14,arrowprops=dict(arrowstyle='->'))
a.plot([3,3],[-3.5,3.5],color='#e0661b',ls='--'); a.text(3.05,-3.3,'a = 3 の線\n（右の図）',color='#e0661b',fontsize=12)
a.set_xlim(0,4); a.set_ylim(-4,4); a.set_xlabel('条件 a（分かれの強さ）',fontsize=15); a.set_ylabel('条件 b（押す強さ）',fontsize=15)
a.set_title('カスプ：x³ − ax − b = 0 の解の数',fontsize=17)
b=ax[1]; x=np.linspace(-2.3,2.3,600); th=x**3-3*x
up=x<=-1; mid=(x>-1)&(x<1); dn=x>=1
b.plot(th[up],x[up],color='#0a7fa8',lw=3); b.plot(th[dn],x[dn],color='#0a7fa8',lw=3); b.plot(th[mid],x[mid],color='#0a7fa8',lw=2,ls=':')
b.annotate('',(2,2),(2,-1),arrowprops=dict(arrowstyle='-|>',color='#c98200',lw=3)); b.text(2.1,0.4,'行き：b = 2 で\n上へ跳ぶ',color='#c98200',fontsize=13)
b.annotate('',(-2,-2),(-2,1),arrowprops=dict(arrowstyle='-|>',color='#c98200',lw=3)); b.text(-3.9,-0.6,'帰り：b = −2 で\n下へ跳ぶ',color='#c98200',fontsize=13)
b.text(-3.9,1.9,'点線：不安定な均衡',fontsize=12,color='#5b6b7a')
b.set_xlim(-4,4); b.set_ylim(-2.5,2.5); b.set_xlabel('条件 b',fontsize=15); b.set_ylabel('状態 x',fontsize=15); b.set_title('a = 3 のときの履歴（ヒステリシス）',fontsize=17)
fig.tight_layout(); buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor='white'); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('ym_SM02_cusp_hysteresis.jpg',quality=95)
