"""Finite-grid marginal likelihood for Doppler IQ. Speeds in m/s except where marked."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
from scipy.special import softmax
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import benchmark as ref

A = ref.Acquisition()
GRID = ref.GRID
K = 4*np.pi*A.f0/ref.C
T = A.times
DT = np.subtract.outer(T, T)
U = A.tissue_speeds
W = (0, 1, 2, 4, 8, 16)  # standard deviation in mm/s
P = (30, 20, 40)         # power ratio in dB, nominal first
OUT = Path(__file__).resolve().parent / 'output'
N = 2048
SEED = 22122026
SCENARIOS = {**{f'w{w}': (w, 30) for w in W},
             'weak': (4,20), 'strong': (4,40), 'offgrid': (6,35),
             'continuous': (4,30), 'drift': (4,30), 'two_lobes': (4,30),
             'tail': (4,30), 'wide': (24,30), 'short_tau': (4,30),
             'profile': (4,30), 'mixture': (None,None)}
EXTRA = ('w0','w4','w16','wide','tail','short_tau','mixture','profile','new_gauss','new_lorentz')
# Added after initial stress tests. Negative entries encode Lorentzian HWHM (mm/s).
EXT_W = W+(24,32,-.1,-.3,-1.)
I,J = np.triu_indices(A.n,1)

def kernel(w):
    # Characteristic function of a continuous Gaussian velocity spectrum.
    return np.exp(-0.5*(K*w*1e-3*DT)**2)

def components(u,w,db,grid=GRID,tau=.002):
    d = A.phasor(grid)
    b = d[:,:,None]*np.exp(-abs(DT)/tau)*d[:,None,:].conj()
    rho = kernel(w) if w>=0 else np.exp(-K*abs(w)*.001*abs(DT))
    t = 10.**(db/10)*rho*np.exp(1j*K*u*DT)
    return b + t + np.eye(A.n)*10.**(-A.snr_db/10)

def pack(h,scale=1.):
    # Real Frobenius product of Hermitian matrices, with off-diagonals counted twice.
    z = h[:,I,J]*scale
    return np.column_stack((h.diagonal(axis1=1,axis2=2).real,z.real,z.imag))

def bank(u,w,db,grid=GRID,tau=.002):
    c = components(u,w,db,grid,tau)
    l = np.linalg.cholesky(c)
    logdet = 2*np.log(l.diagonal(axis1=1,axis2=2).real).sum(1)
    il = np.linalg.inv(l)
    return np.ascontiguousarray(pack(il.conj().transpose(0,2,1)@il,2.)), logdet

def synth(name,n=N):
    if name=='original':
        v = np.random.default_rng(ref.SEED).choice(GRID,ref.COUNT)
        u = np.random.default_rng(ref.SEED+1).choice(U,ref.COUNT)
        return sum(ref.simulate(A,v,np.random.default_rng(ref.SEED+1))),v,u,np.zeros(len(v)),np.full(len(v),30.),np.zeros(len(v))
    if name.startswith('new_'):
        return held_out(name,n)
    width,power = SCENARIOS[name]
    rng = np.random.default_rng(SEED)
    def cn():
        return (rng.normal(size=(n,A.n))+1j*rng.normal(size=(n,A.n)))/np.sqrt(2)
    v = rng.uniform(-2,2,n)
    u = rng.choice(U,n)
    zb,zt,ze = cn(),cn(),cn()
    r = np.zeros(n)
    if name=='profile':
        r = rng.uniform(0,1,n)
        v = 1.4*(1-r*r)
    if name=='continuous':
        u = rng.uniform(-.008,.008,n)
    if name=='mixture':
        w,db = rng.choice(W,n),rng.choice(P,n)
    else:
        w,db = np.full(n,width),np.full(n,power)
    tau = .001 if name=='short_tau' else A.coherence
    blood = (zb@np.linalg.cholesky(np.exp(-abs(DT)/tau)).T)*A.phasor(v)
    tissue = np.zeros_like(zt)
    for s in np.unique(w):
        cov = kernel(s)
        if name=='tail':
            # Lorentzian, same correlation magnitude at 1 ms as sigma=4 mm/s.
            cov = np.exp(-.5*(K*s*1e-3)**2*.001*abs(DT))
        if name=='two_lobes':
            # Equal Gaussian lobes of SD 1 mm/s, total SD 4 mm/s.
            cov = kernel(1)*np.cos(K*np.sqrt(15)*.001*DT)
        d,q = np.linalg.eigh(cov)
        assert d.min()>-1e-10
        root = (q*np.sqrt(np.maximum(d,0)))@q.T
        tissue[w==s] = zt[w==s]@root.T
    tissue *= A.phasor(u)*10.**(db[:,None]/20)
    if name=='drift':
        # Centroid velocity changes by 16 mm/s from first to last pulse.
        tissue *= np.exp(.5j*K*(.016/T[-1])*(T-T[-1]/2)**2)
    return blood+tissue+ze*10**(-A.snr_db/20),v,u,w,db,r

def held_out(name,n):
    # Independent from initial sweep. Same innovations between these two scenarios.
    rng = np.random.default_rng(SEED+973)
    v = rng.uniform(-2,2,n)
    u = rng.uniform(-.012,.012,n)
    db = rng.uniform(20,40,n)
    tau = rng.uniform(.001,.002,n)
    z = rng.uniform(0,1,n)
    if name=='new_gauss':
        w = 16*z
        cov = np.exp(-.5*(K*w[:,None,None]*.001*DT)**2)
    elif name=='new_lorentz':
        w = -10**(z-1)
        cov = np.exp(K*w[:,None,None]*.001*abs(DT))
    else:
        raise ValueError(name)
    def cn():
        return (rng.normal(size=(n,A.n))+1j*rng.normal(size=(n,A.n)))/np.sqrt(2)
    def draw(c):
        d,q = np.linalg.eigh(c)
        assert np.min(d)>-1e-10
        root = (q*np.sqrt(np.maximum(d,0))[:,None,:])@q.transpose(0,2,1)
        return np.einsum('bij,bj->bi',root,cn())
    b = draw(np.exp(-abs(DT)/tau[:,None,None]))*A.phasor(v)
    tissue = draw(cov)*A.phasor(u)*10.**(db[:,None]/20)
    return b+tissue+cn()*.1,v,u,w,db,np.zeros(n)

def score(ll,v):
    p = softmax(ll,axis=1)
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    k = lambda x: np.floor(x/A.period+.5).astype(int)
    orders = np.unique(k(GRID))
    pk = p@(k(GRID)[:,None]==orders)
    hit = k(v)[:,None]==orders
    cdf = p.cumsum(1)
    quant = lambda q: GRID[np.argmax(cdf>=q,axis=1)]
    results = dict(mean=p@GRID,mode=GRID[p.argmax(1)],order=orders[pk.argmax(1)],
                   ktrue=k(v),confidence=pk.max(1),ptrue=pk[hit],brier=((pk-hit)**2).sum(1))
    for level in (50,80,95):
        results[f'lo{level}'] = quant((100-level)/200)
        results[f'hi{level}'] = quant((100+level)/200)
    return results

def run(name):
    t0 = time.time()
    y,v,u,w,db,r = synth(name)
    x = pack(y[:,:,None]*y[:,None,:].conj())
    records = dict(v=v,u=u,w=w,db=db,r=r)
    def save(model,ll):
        records.update({model+'_'+k:z for k,z in score(ll,v).items()})
    full = None
    for power in P:
        width = None
        for s in W:
            mix = None
            for speed in U:
                prec,ld = bank(speed,s,power)
                logp = x@prec.T
                logp += ld
                logp *= -1
                if power==30 and s==0 and speed==0:
                    save('stationary',logp)
                if mix is None:
                    mix = logp
                else:
                    np.logaddexp(mix,logp,out=mix)
            if power==30 and s==0:
                save('rank1',mix)
            if (name=='original' or name in SCENARIOS) and np.all(w==s) and np.all(db==power):
                save('given',mix) # nominal Gaussian likelihood given true scale and power
            if width is None:
                width = mix
            else:
                np.logaddexp(width,mix,out=width)
        if power==30:
            save('width',width)
        if full is None:
            full = width
        else:
            np.logaddexp(full,width,out=full)
    save('joint',full)
    if name in EXTRA:
        # Keep equal prior weight per nuisance tuple. 'full' is the unnormalized
        # sum over the original 54 tuples, so these terms enter exactly once.
        if name=='tail':
            true_hwhm = -.5*K*.004**2*.001*1000
            exact = None
            for speed in U:
                prec,ld = bank(speed,true_hwhm,30)
                term = -(x@prec.T)-ld
                exact = term if exact is None else np.logaddexp(exact,term)
            save('tailknown',exact)
        for tau in (.002,.001):
            for power in P:
                for s in EXT_W:
                    if tau==.002 and s in W:
                        continue
                    for speed in U:
                        prec,ld = bank(speed,s,power,tau=tau)
                        term = x@prec.T
                        term += ld
                        term *= -1
                        np.logaddexp(full,term,out=full)
        save('extended',full)
    np.savez_compressed(OUT/(name+'.npz'),**records)
    print(name,len(v),round(time.time()-t0,2),'s',flush=True)

if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,default=2)
    cli.add_argument('cases',nargs='*')
    args = cli.parse_args()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run,args.cases or ['original',*SCENARIOS,'new_gauss','new_lorentz']))
