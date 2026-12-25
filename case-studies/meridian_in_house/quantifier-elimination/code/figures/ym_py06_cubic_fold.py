# -*- coding: utf-8 -*-
"""
『量化子の消去』補助資料02 第3節の図：x^3 - 3x = θ の解の形と、傾きが縦になる折れ目。

動かし方：python ym_py06_cubic_fold.py
同じフォルダに ym_SM01_cubic_fold.jpg を書き出す。日本語の表示には Noto Sans CJK のフォントが必要。
"""
import io, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
x=np.linspace(-2.3,2.3,600); th=x**3-3*x
fig,ax=plt.subplots(1,2,figsize=(14,6),dpi=120)
a=ax[0]
a.axvspan(-2,2,color='#efe2c8',alpha=0.8,label='解が３つある範囲（−2 < θ < 2）')
a.plot(th,x,color='#0a7fa8',lw=3)
for xf,tf in ((1,-2),(-1,2)):
    a.plot(tf,xf,'o',ms=11,mfc='white',mec='#2f6fd6',mew=2.5)
a.annotate('折れ目（x = 1, θ = −2）',(-2,1),(-4.6,1.9),fontsize=14,arrowprops=dict(arrowstyle='->'))
a.annotate('折れ目（x = −1, θ = 2）',(2,-1),(1.0,-2.2),fontsize=14,arrowprops=dict(arrowstyle='->'))
a.axvline(1,color='#e0661b',ls='--'); a.text(1.08,2.05,'θ = 1：解は３つ',color='#e0661b',fontsize=13)
a.set_xlim(-5,5); a.set_ylim(-2.4,2.4); a.set_xlabel('θ（配り方の代わり）',fontsize=15); a.set_ylabel('x（均衡価格の代わり）',fontsize=15)
a.set_title('x³ − 3x = θ を、θ の側から見る',fontsize=17); a.legend(loc='lower right',fontsize=12)
b=ax[1]
xs=np.array([2,1.5,1.1,1.01]); sl=1/(3*xs**2-3)
xx=np.linspace(1.005,2.2,400); b.plot(xx,1/(3*xx**2-3),color='#0a7fa8',lw=3)
for xv,s in zip(xs,sl): b.plot(xv,s,'o',color='#e0661b',ms=9); b.annotate(f'x = {xv}：{s:.3g}',(xv,s),((xv-0.45) if xv>1.8 else xv+0.12,s*1.6+0.2),fontsize=13)
b.set_yscale('log'); b.axvline(1,color='#2f6fd6',ls='--'); b.text(1.02,0.06,'x = 1 で\n分母が０',color='#2f6fd6',fontsize=13)
b.set_xlabel('x',fontsize=15); b.set_ylabel('傾き dx/dθ = 1/(3x² − 3)（対数の目盛り）',fontsize=14); b.set_title('折れ目に近づくほど、傾きが大きくなる',fontsize=17)
fig.tight_layout()
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor='white'); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('ym_SM01_cubic_fold.jpg',quality=95)
