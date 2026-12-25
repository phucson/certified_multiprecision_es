"""Rational implementation of Theorem 6.7. All inputs must be rationals.
Returns feasible anchored widths and a rational upper bound on incremental work.
The result solves the full robust problem to relative accuracy delta if pinned.
"""
from fractions import Fraction as Q
from math import ceil
from itertools import product

def tail(v,m):
    return sum(sorted(v, reverse=True)[:m], Q(0))

def option(d,q,z,s,p):
    if not d or not z: return d
    a,b=p.numerator,p.denominator
    low,high=(1+z/q)**b,(1+(z+s)/q)**b
    left,right=Q(0),d
    while True:
        x=(left+right)/2
        r=(d/x)**a
        if r>high: left=x
        elif r<low: right=x
        else: return x

def solve(l,u,q,m,eps,p=2,delta=Q(1,4),force_general=False):
    l,u,q=[list(map(Q,z)) for z in (l,u,q)]
    eps,p,delta=map(Q,(eps,p,delta))
    assert 0<delta<1 and p>0 and eps>0 and 1<=m<=len(l)==len(u)==len(q)
    d=[y-x for x,y in zip(l,u)]
    assert all(x>=0 for x in d)
    t=sorted(l,reverse=True)[m-1]
    pinned=sorted(u,reverse=True)[m-1]==t
    C=tail(l,m)+m*eps
    E=tail(u,m)-C
    if E<=0:return d,Q(0)
    I=[i for i,x in enumerate(d) if x]
    n=len(I)
    assert all(q[i]>0 for i in I)
    G=E*min(p*q[i]/d[i] for i in I)
    upper=sum(q[i]*(max(Q(1),d[i]/eps)**ceil(p)-1) for i in I)
    J=ceil(4*n/delta)+n
    best=None
    while True:
        s=delta*G/(4*n)
        widths=[[option(d[i],q[i],j*s,s,p) for j in range(J+1 if d[i] else 1)] for i in range(len(l))]
        U=[[min(u[i],max(l[i],t)+w) for w in row] for i,row in enumerate(widths)]
        thresholds=[t] if pinned and not force_general else sorted(set(x for row in U for x in row))
        for nu in thresholds:
            limit=C-m*nu
            if limit<0 or sum(max(0,row[-1]-nu) for row in U)>limit:continue
            states={0:(Q(0),())}
            for row in U:
                costs=[max(Q(0),x-nu) for x in row]
                new={}
                for h,(val,path) in states.items():
                    for j,x in enumerate(costs):
                        if h+j>J or (best and (h+j+n)*s>=best[1]):break
                        if x+val<=limit and (h+j not in new or x+val<new[h+j][0]):
                            new[h+j]=(x+val,path+(j,))
                        if x==0:break
                states=new
            if states:
                h=min(states)
                w=[r[j] for r,j in zip(widths,states[h][1])]
                best=w,(h+n)*s
        if G>=upper or (best and best[1]<=G):break
        G*=2
    assert best
    w,B=best
    assert tail([min(b,max(a,t)+v) for a,b,v in zip(l,u,w)],m)<=C
    return w,B

def check():
    # Pinned cases. Exact optimum by enumerating all active subsets in
    # the homogeneous-ratio Partition construction (strictly convex branch).
    for a in ([1,5,6],[2,3,5,8],[3,3,3,3],[2,4,5,9],[4,6,7,9],[3,5,7,11]):
        m=len(a)+1
        S=Q(sum(a),2)
        opt=min(A*(256/min(Q(11),11-3*S/A)**2-1)
                for A in {sum(i*j for i,j in zip(a,b)) for b in product([0,1],repeat=len(a))} if 11*A>3*S)
        w,B=solve([-5*x for x in a]+[0]*m,[11*x for x in a]+[0]*m,list(a)+[0]*m,m,19*S/m,2,Q(1,5))
        K=sum(x*((16*x/v)**2-1) for x,v in zip(a,w))
        assert opt<=K<=B<=Q(6,5)*opt
        print(a,'known optimum',float(opt),'returned work',float(K),'bound',float(B))
    # Noninteger p, equal costs. Common lower endpoints give the known
    # uniform optimum at m=1. The upper order statistic is not pinned.
    for p in (Q(1),Q(1,2),Q(3,2),Q(2)):
        w,B=solve([0,0],[4,4],[1,1],1,1,p,Q(1,4))
        opt=2*(2**(2*p)-1)
        assert max(w)<=1 and opt<=B<=Q(5,4)*opt
        print('free upper threshold, p',p,'known optimum',opt,'bound',float(B))

if __name__=='__main__':check()
