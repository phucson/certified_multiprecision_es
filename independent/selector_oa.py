"""Small independent implementation of tail-set separation, without screening.
Python 3.12, NumPy, SciPy. tau applies to incremental work. Floating-point
solver checks are diagnostics, not certified exact arithmetic.
"""
from itertools import combinations
from time import perf_counter
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

def solve(l,u,q,m,budget,p=2,tau=0.001):
    l,u,q=map(lambda x:np.array(x,dtype=float),(l,u,q))
    n=len(l); d=u-l; v=np.flatnonzero(d>0); lo=l.min()
    def cost(w):
        return np.sum(q[v]*((d[v]/w[v])**p-1))
    def separate(w):
        best=-np.inf
        for S in combinations(range(n),m):
            b=l.copy(); sub=list(S); b[sub]=u[sub]-w[sub]
            val=u[sub].sum()-np.sort(b)[-m:].sum()
            if val>best: best=val; winner=S
        return best,winner
    if separate(d)[0]<=budget:return 0.,0.,0,0
    inc=np.minimum(d,budget/m); U=cost(inc); L=0.
    lower=np.zeros(n); lower[v]=.98*d[v]*(1+U/q[v])**(-1/p)
    tangent=[d,lower]; blocks=[]
    for it in range(1,501):
        k=2*n*(1+len(blocks)); c=np.zeros(k); c[n:2*n]=1
        lb=np.zeros(k); lb[:n]=lower
        ub=np.full(k,np.inf); ub[:n]=d
        integer=np.zeros(k)
        rows=[]; cols=[]; vals=[]; rhs=[]
        def add(pairs,r):
            for i,x in pairs: rows.append(len(rhs)); cols.append(i); vals.append(x)
            rhs.append(r)
        for z in tangent:
            for i in v:
                g=q[i]*(d[i]/z[i])**p
                add([(i,-p*g/z[i]),(n+i,-1)],q[i]-(1+p)*g)
        for a,S in enumerate(blocks):
            y=2*n*(1+a); h=y+n
            integer[y:h]=1;ub[y:h]=1
            add([(y+i,1) for i in range(n)],m)
            add([(y+i,-1) for i in range(n)],-m)
            for i in range(n):
                add([(h+i,1),(y+i,lo-u.max())],0)
                if i in S:add([(h+i,1),(i,1)],u[i]-lo)
                else:add([(h+i,1)],l[i]-lo)
            add([(h+i,-1) for i in range(n)],budget+m*lo-u[list(S)].sum())
        A=coo_matrix((vals,(rows,cols)),shape=(len(rhs),k)).tocsc()
        res=milp(c,integrality=integer,bounds=Bounds(lb,ub),
                 constraints=LinearConstraint(A,-np.inf,rhs),
                 options={'mip_rel_gap':1e-8,'mip_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        assert res.success,res.message
        L=max(L,res.fun if not blocks else res.mip_dual_bound)
        if U-L<=tau: break
        w=np.clip(res.x[:n],lower,d)
        gap,S=separate(w)
        if gap<=budget+1e-7:
            if gap>budget:
                w[v]-=gap-budget+1e-10
                assert min(w[v])>0 and separate(w)[0]<=budget
            if cost(w)<U:inc=w; U=cost(w)
        else:
            assert S not in blocks,(gap-budget,S)
            blocks.append(S)
        tangent.append(w)
    else:raise RuntimeError('iteration cap')
    assert separate(inc)[0]<=budget+1e-7 and U>=L-1e-6
    return L,U,len(blocks),it

if __name__=='__main__':
    for kind in ['overlap','partition','staggered']:
        records=[]
        for seed in range(10):
            r=np.random.default_rng(seed)
            if kind=='partition':
                a=np.repeat(r.integers(1,6,2),2)
                l=np.r_[-5*a,np.zeros(5)];u=np.r_[11*a,np.zeros(5)]
                q=np.r_[a,np.zeros(5)];m=5;budget=19*a.sum()/2;target=3*a.sum()/2
            elif kind=='overlap':
                l=np.zeros(6);u=l+10;q=np.ones(6);m=3;budget=12;target=6*((10/4)**2-1)
            else:
                l=r.integers(-5,6,6);u=l+r.integers(4,12,6);q=r.integers(1,5,6)
                m=3;budget=.6*(np.sort(u)[-m:].sum()-np.sort(l)[-m:].sum());target=None
            if kind=='overlap':
                budget=3*(3+seed/4);target=6*((30/budget)**2-1)
            t=perf_counter(); L,U,b,it=solve(l,u,q,m,budget)
            if target is not None:assert L-1e-6<=target<=U+1e-6
            records.append((U-L,b,it,perf_counter()-t))
            print(kind,seed,L,U,b,it,target,flush=True)
        print(kind,'max gap, blocks, iterations, seconds',np.max(records,axis=0),flush=True)
