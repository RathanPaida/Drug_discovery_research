"""Regenerate manuscript figures from anonymous aggregate data."""
import pandas as pd,numpy as np
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
out=Path(__file__).resolve().parent
data=out/'tables'
def read(n):return pd.read_csv(data/f'{n}.csv')
teal='#007569'
blue='#243B64'
rust='#AA4323'
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelcolor':blue,'xtick.color':blue,'ytick.color':blue})
def grid(a):
    a.grid(axis='y',alpha=.22)
    a.set_axisbelow(True)
def save(f,name):
    f.savefig(out/'figures'/f'{name}.pdf',bbox_inches='tight',pad_inches=.03)
    plt.close(f)
c=read('capacity').query('cap<=275')
f,axes=plt.subplots(1,2,figsize=(7.05,2.38),layout='constrained')
a,b=axes
for x in axes:
    grid(x)
    x.set_xscale('log')
    x.set_xticks([1,2,5,10,25,50,100,275],['1','2','5','10','25','50','100','275'])
    x.set_xlabel('Scaffold cap (log scale)')
a.plot(c.cap,c.joint_ceiling,'o-',color=teal,ms=4)
a.axhline(51,color=rust,lw=1,ls='--')
a.text(1.08,54,'Original count (51)',color=rust,fontsize=7)
a.set(ylabel='Maximum joint count',ylim=(0,85))
b.plot(c.cap,c.at_ceiling,'s-',color=blue,ms=3)
b.set(ylabel='Minimum replacements at ceiling',ylim=(-40,1250))
for i in [1,10,100]:
    val=c.query('cap==@i').at_ceiling.iloc[0]
    b.annotate(str(val),(i,val),xytext=(4,3),textcoords='offset points',fontsize=7)
save(f,'bounds')
m=read('methods')
f,(a,b)=plt.subplots(1,2,figsize=(7.05,2.28),layout='constrained')
x=np.arange(5)
labels=['Pareto','Reward','No AD','No sel.','Margin']
for i,(v,col,txt) in enumerate([('domain',teal,'In domain'),('positive',blue,'Positive margin')]):
    a.bar(x+(i-.5)*.36,m[v]/1500,width=.36,color=col,label=txt)
a.yaxis.set_major_formatter(PercentFormatter(1))
a.set(ylabel='Fraction of list',ylim=(0,1.07))
a.legend(frameon=False,fontsize=7,loc='upper left')
b.bar(x,m.joint,color=teal,width=.6)
b.axhline(78,ls='--',color=rust,lw=1)
b.text(2.1,80,'Pool limit (78)',color=rust,fontsize=7)
for i,v in enumerate(m.joint):b.text(i,v+1,str(v),ha='center',fontsize=7)
b.set(ylabel='Joint count',ylim=(0,90))
for ax in (a,b):
    ax.set_xticks(x,labels,rotation=20,ha='right')
    grid(ax)
save(f,'ranking')
forest=read('forest')
f,a=plt.subplots(figsize=(3.35,1.7),layout='constrained')
for i,(name,color) in enumerate([('fixed',teal),('regrouped',blue)]):
    z=forest.query('setting==@name').rmse
    a.scatter(z,i+np.random.default_rng(125+i).uniform(-.14,.14,len(z)),s=11,c=color,alpha=.78)
    a.plot([z.median()]*2,[i-.22,i+.22],color=rust,lw=1.5)
a.set(yticks=[0,1],yticklabels=['Tree seed','Fold allocation'],xlabel='Pooled out-of-fold RMSE',ylim=(-.4,1.4))
a.grid(axis='x',alpha=.2)
save(f,'forest')
if (data/'controls.csv').exists():
    v=read('controls')
    f,axes=plt.subplots(1,3,figsize=(7.1,2.2),layout='constrained')
    for a,field,title in zip(axes,['reward_per_draw','distinct','profile'],['Reward per raw draw','Distinct structures','Profile passes after exclusions']):
        for s,col,mk in zip([42,101,202],[teal,rust,blue],['o','s','^']):
            vals=v[v.seed==s].set_index('arm')[field].reindex(['library','prior','agent'])
            a.plot(range(3),vals,color=col,marker=mk,ms=4,label=str(s),lw=1)
        a.set_xticks(range(3),['Library','Prior','Agent'])
        a.set_title(title,fontsize=8)
        a.set_ylim(bottom=0)
        grid(a)
    axes[0].legend(frameon=False,fontsize=7)
    save(f,'controls')
