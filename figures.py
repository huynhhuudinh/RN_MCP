"""Plots and numerical summaries. No lines interpolate the discrete estimates."""
from reproduce import *
from sweep import mu0,p0
def load(name):
    with open(ROOT/name) as f:return [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
rows=load('sharing.csv')
data=load('branches.csv')
fig,ax=plt.subplots(3,1,figsize=(7.1,7.1),gridspec_kw={'height_ratios':[1,1,1.1]})
for a,key,yl in zip(ax,['mu','p'],['Abundance bias','Detection bias']):
    for t,col,mark in [(50,'#006872','o'),(75,'#c3481c','s')]:
        rr=[r for r in rows if r['T']==t]
        a.scatter([r['c'] for r in rr],[r[key]-r[key+'0'] for r in rr],s=13,c=col,marker=mark,label=f'{t} visits')
        sel=[r for r in rr if r['shared']==1 or (t==75 and r['shared']==1.5)]
        a.scatter([r['c'] for r in sel],[r[key]-r[key+'0'] for r in sel],s=65,edgecolors='black',facecolors='none',linewidths=1.,zorder=5)
    a.set_ylabel(yl)
    a.axvspan(.941/mu0,.9412/mu0,color='#111',lw=.8,alpha=.45)
ax[0].legend(frameon=False,loc='upper right',ncol=2)
ax[0].tick_params(labelbottom=False)
ax[1].set_xlabel('Shared fraction, c')
x=np.array([r['shared'] for r in data])
for k,col,ls,lab in [('conventional','#006872','-','Higher abundance, lower detection'),('reversed','#c3481c','--','Lower abundance, higher detection')]:
    ax[2].plot(x,[r[k+'_KL'] for r in data],c=col,ls=ls,label=lab,lw=1.8)
ax[2].axvspan(.941,.9412,color='#777',alpha=.24)
ax[2].set_xlabel(r'Shared mean, $\lambda=c\mu_0$ (75 visits)')
ax[2].set_ylabel('KL per site')
ax[2].legend(frameon=False,fontsize=9,loc='lower left')
for i,a in enumerate(ax):
    if i<2:a.axhline(0,ls=':',color='#222',lw=1.1)
    a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.14)
    a.text(-.18,1.01,chr(65+i),transform=a.transAxes,weight='bold')
fig.tight_layout()
fig.savefig(ROOT/'sharing.pdf')
