"""Recompute cost and full feasibility by the independent two-tree code."""
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'independent'))
from verify import sweep
files=sorted(Path('audit/extended').glob('plan_*.npz'))
assert len(files)==9
for path in files:
    with np.load(path) as data:
        l,u,c,w,m,p,eps,lb,ub=(data[k] for k in ('l','u','c','w','m','p','eps','lb','ub'))
        m=int(m);p=float(p)
        d=u-l; v=d>0
        assert np.all(w[v]>0) and np.all(w<=d+1e-10) and np.all(w[~v]==0)
        K=np.sum((c[v]/w[v])**p-(c[v]/d[v])**p)
        assert abs(K-ub)<=1e-5 and lb<=ub+1e-6
        # Direct evaluation at sorted, restricted breakpoints.
        low=np.sort(l)[-m];hi=np.sort(u-w)[-m]
        ts=np.unique(np.r_[l,u-w])
        def value(t):
            x=np.clip(t,l,u-w)
            return (np.sort(x+w)[-m:].sum()-np.sort(x)[-m:].sum())/m
        gap=max(value(t) for t in ts if low-1e-10<=t<=hi+1e-10)
        # Apply the second implementation on the retained core to reduce cancellation.
        keep=(u>low)|((d==0)&(u==low))
        sweep_val=sweep(l[keep].tolist(),u[keep].tolist(),w[keep].tolist(),m)/m
        assert abs(gap-sweep_val)<1e-8 and gap<=eps+1e-8
        print(path.name, 'direct minus target',float(gap-eps),'sweep minus direct',float(sweep_val-gap),'cost minus reported',float(K-ub))
with np.load('audit/replay/adaptive.npz') as data:
    l,u,c,req,ref,L,U,Y,m,eps=(data[k] for k in ('l','u','c','requested','reference','lower','upper','loss','m','eps'))
    m=int(m)
    def K(w):
        keep=(u>l)
        return np.sum(c[keep]*(1/w[keep]-1/(u-l)[keep]))
    assert K(req)<=K(ref)+1e-5
    assert np.all(U-L<=req+1e-8) and np.all(L<=U)
    assert (np.sort(U)[-m:].sum()-np.sort(L)[-m:].sum())/m<=eps+1e-8
    print('requested, reference, realized',K(req),K(ref),K(U-L))
    for level in [20,50,100]:
        good=(Y>=l-1e-9)&(Y<=u+1e-9)
        bound=np.sort(l[good])[-level]
        omitted=np.maximum(Y,u)[~good].max()
        assert omitted<bound
        print('tail size',level,'verified pilot cutoff',bound,'max omitted',omitted)
