"""Generate print and screen figures from saved summaries and packet arrays."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from spectra import W, OUT
ink='#16324A'
teal='#00766A'
rust='#BC4B26'
purple='#68549B'
pale='#D9E3E8'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':pale,'text.color':ink,
    'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold',
    'axes.titlelocation':'left','axes.titlesize':11,'axes.titlepad':9,'xtick.major.size':0,
    'ytick.major.size':0,'legend.frameon':False,'legend.fontsize':10})
def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=pale,linewidth=.7)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
def finish(fig,filename):
    handles,labels=fig.axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=len(labels),loc='upper center',bbox_to_anchor=(.5,1.005))
    for ext in ['png','pdf']:
        fig.savefig(OUT/(filename+'.'+ext),dpi=210,facecolor='white')
    plt.close(fig)
def main():
    df=pd.read_csv(OUT/'metrics.csv').set_index(['case','model'])
    fig,axes=plt.subplots(1,3,figsize=(10,3.55))
    fig.subplots_adjust(left=.045,right=.985,wspace=.27,top=.75,bottom=.22)
    for ax,k,title,mul,lim in zip(axes,['rmse','accuracy','coverage95'],
        ['RMSE (m/s)','Correct order (%)','95% coverage (%)'],[1,100,100],[1.3,103,103]):
        style(ax)
        for m,color,label,marker in [('rank1',rust,'Rank one','o'),('joint',teal,'Unknown width and power','s'),
                                      ('given',ink,'Known width and power','x')]:
            values=[df.loc[(f'w{w}',m),k]*mul for w in W]
            ax.plot(range(6),values,color=color,marker=marker,lw=2 if m!='given' else 1,
                    ms=5,label=label,ls='--' if m=='given' else '-')
        ax.set_xticks(range(6),W)
        ax.set_ylim(-.02*lim,lim)
        if k=='coverage95':
            ax.axhline(95,color=purple,lw=1,ls=':',zorder=1)
        ax.set_title(title)
    fig.text(.5,.045,'Tissue velocity SD (mm/s)  ·  30 dB  ·  tested levels',ha='center')
    finish(fig,'dispersion')
    rel=pd.read_csv(OUT/'reliability.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    fig.subplots_adjust(left=.075,right=.975,wspace=.26,top=.76,bottom=.19)
    for ax,case,title in zip(axes,['new_gauss','new_lorentz'],['Gaussian spectra','Lorentzian spectra']):
        style(ax)
        ax.plot([0,100],[0,100],ls=':',color=ink)
        for m,color,label,marker in [('joint',teal,'Gaussian model','o'),('extended',purple,'Expanded model','s')]:
            r=rel[(rel.case==case)&(rel.model==m)]
            ax.plot(100*r.confidence,100*r.accuracy,color=color,marker=marker,label=label,lw=1.6,ms=5)
        ax.set(xlim=(0,103),ylim=(0,104),xlabel='Mean predicted order probability (%)',ylabel='Correct order (%)')
        ax.set_title(title)
    finish(fig,'calibration')
    d=dict(np.load(OUT/'profile.npz'))
    fig,axes=plt.subplots(1,2,figsize=(10,3.75))
    fig.subplots_adjust(left=.07,right=.98,wspace=.27,top=.76,bottom=.19)
    x=np.linspace(0,1,150)
    axes[0].plot(x,1.4*(1-x**2),color=ink,ls='--',label='True profile',lw=1.6)
    for ax,title in zip(axes,['Mean velocity (m/s)','Local RMSE (m/s)']):
        style(ax)
        ax.set_title(title)
        ax.set(xlim=(0,1),ylim=(-.08,1.53),xlabel='Normalized radius  r/R')
        ax.axvspan(.9,1,color='#F9ECDE',zorder=-1)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
        for m,color,label in [('rank1',rust,'Rank one'),('joint',teal,'Unknown width and power')]:
            bins=np.array_split(np.argsort(d['r']),24)
            y=d[m+'_mean']
            val=[y[ix].mean() if ax==axes[0] else np.sqrt(np.mean((d['v'][ix]-y[ix])**2)) for ix in bins]
            ax.plot([d['r'][ix].mean() for ix in bins],val,marker='o',ms=3.5,lw=1.7,color=color,label=label)
    finish(fig,'profile')
if __name__=='__main__':
    main()
