# -*- coding: utf-8 -*-
"""
『量化子の消去』補助資料02 第13節の図：２社のクールノーの競争の反応曲線と、１社目の費用が上がったときの均衡の移動。

動かし方：python ym_py09_cournot_reaction.py
同じフォルダに ym_SM04_cournot_reaction.jpg を書き出す。
"""
import io, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
a,b,c2=100,1,10
q=np.linspace(0,60,300)
fig,ax=plt.subplots(figsize=(9,8),dpi=120)
for c1,ls,lab in ((10,'-','c1 = 10'),(25,'--','c1 = 25')):
    r1=(a-c1-b*q)/(2*b)  # q1 as function of q2
    ax.plot(r1,q,color='#0a7fa8',ls=ls,lw=2.5,label=f'１社目の反応曲線（{lab}）')
    q1=(a-2*c1+c2)/(3*b); q2=(a-2*c2+c1)/(3*b)
    ax.plot(q1,q2,'o',ms=10,color='#e0661b'); ax.annotate(f'均衡 ({q1:.1f}, {q2:.1f})',(q1,q2),(q1+3,q2+3),fontsize=13)
r2=(a-c2-b*q)/(2*b); ax.plot(q,r2,color='#2f6fd6',lw=2.5,label='２社目の反応曲線（c2 = 10）')
ax.set_xlim(0,60); ax.set_ylim(0,60); ax.set_xlabel('１社目の生産量 q1',fontsize=15); ax.set_ylabel('２社目の生産量 q2',fontsize=15)
ax.set_title('１社目の費用が15上がると、２社目の生産量は 15/(3b) = 5 増える',fontsize=15)
ax.legend(fontsize=12); fig.tight_layout()
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor='white'); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('ym_SM04_cournot_reaction.jpg',quality=95)
