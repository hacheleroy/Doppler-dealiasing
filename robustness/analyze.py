"""Aggregate packet scores and paired percentile intervals. Run after spectra.py."""
import numpy as np
import pandas as pd
from spectra import SCENARIOS, OUT, W

MODELS = ['stationary','rank1','width','joint','given','extended','tailknown']
def summarize(d,m,mask):
    v = d['v'][mask]
    get = lambda k:d[m+'_'+k][mask]
    e = get('mean')-v
    ok = get('order')==get('ktrue')
    row = dict(n=len(v),rmse=np.sqrt(np.mean(e**2)),mae=np.abs(e).mean(),
               bias=e.mean(),along_flow_bias=(e*np.sign(v)).mean(),
               map_rmse=np.sqrt(np.mean((get('mode')-v)**2)),
               accuracy=ok.mean(),confidence=get('confidence').mean(),
               brier=get('brier').mean(),nll=-np.log(np.maximum(1e-300,get('ptrue'))).mean(),
               errors_over_05=(np.abs(e)>.5).mean())
    for q in (50,80,95):
        lo,hi = get('lo'+str(q)),get('hi'+str(q))
        covered = (lo<=v)&(v<=hi)
        row[f'coverage{q}'] = covered.mean()
        row[f'width{q}'] = (hi-lo).mean()
    return row,np.stack([e**2,ok,covered,hi-lo,get('brier'),e*np.sign(v)],axis=1)

def analyze():
    rows,paired,regional,reliability = [],[],[],[]
    for name in ['original',*SCENARIOS,'new_gauss','new_lorentz']:
        d = dict(np.load(OUT/(name+'.npz')))
        n = len(d['v'])
        arrays = {}
        for m in MODELS:
            if m+'_mean' not in d:
                continue
            row,arr = summarize(d,m,slice(None))
            for threshold in (80,90,95):
                take = d[m+"_confidence"]>=threshold/100
                row[f"n_pass{threshold}"] = take.sum()
                row[f"accuracy_pass{threshold}"] = arr[take,1].mean() if take.any() else np.nan
            rows.append(dict(case=name,model=m,**row))
            arrays[m] = arr
            for i,idx in enumerate(np.array_split(np.argsort(d[m+'_confidence']),8)):
                reliability.append(dict(case=name,model=m,bin=i,n=len(idx),
                    confidence=d[m+'_confidence'][idx].mean(),accuracy=arr[idx,1].mean()))
            if name=='profile':
                regions = [('center',d['r']<.25),('mid',(d['r']>=.25)&(d['r']<.9)),('wall',d['r']>=.9)]
            else:
                speed = abs(d['v'])
                regions = [('slow',speed<.1),('medium',(speed>=.1)&(speed<1)),('fast',speed>=1)]
            for label,idx in regions:
                sub,_ = summarize(d,m,idx)
                regional.append(dict(case=name,model=m,region=label,**sub))
        # One set of resampling weights per scenario, shared across models.
        x = np.concatenate(list(arrays.values()),axis=1)
        rng = np.random.default_rng(20261222)
        chunks = []
        for _ in range(20):
            ix = rng.integers(n,size=(100,n))
            counts = np.bincount((ix+np.arange(100)[:,None]*n).ravel(),minlength=n*100)
            chunks.append(counts.reshape(100,n)@x/n)
        b = np.vstack([x.mean(axis=0),*chunks]).reshape(2001,len(arrays),6)
        b[:,:,0] = np.sqrt(b[:,:,0])
        bm = dict(zip(arrays,b.transpose(1,0,2)))
        for m,c in [('width','rank1'),('joint','rank1'),('joint','width'),('extended','joint'),
                    ('rank1','stationary'),('joint','given'),('extended','tailknown')]:
            if m not in bm or c not in bm:
                continue
            delta = bm[m]-bm[c]
            low,high = np.quantile(delta[1:],[.025,.975],axis=0)
            for k,metric in enumerate(['rmse','accuracy','coverage95','width95','brier','along_flow_bias']):
                paired.append(dict(case=name,model=m,reference=c,metric=metric,
                                   delta=delta[0,k],low=low[k],high=high[k]))
    d = dict(np.load(OUT/'profile.npz'))
    for label,mask in [('center',d['r']<.25),('mid',(d['r']>=.25)&(d['r']<.9)),('wall',d['r']>=.9)]:
        v = d['v'][mask]
        e = np.array([d[m+'_mean'][mask]-v for m in ['rank1','joint']])
        ix = np.random.default_rng(20261222).integers(0,len(v),(2000,len(v)))
        lo,hi = np.quantile(np.diff(np.mean(e[:,ix]**2,axis=-1)**.5,axis=0),[.025,.975])
        paired.append(dict(case='profile_'+label,model='joint',reference='rank1',metric='rmse',
                     delta=np.diff(np.mean(e**2,axis=-1)**.5)[0],low=lo,high=hi))
    for filename,records in [('metrics',rows),('paired',paired),('regions',regional),('reliability',reliability)]:
        pd.DataFrame(records).to_csv(OUT/(filename+'.csv'),index=False,float_format='%.10g')

if __name__=='__main__':
    analyze()
