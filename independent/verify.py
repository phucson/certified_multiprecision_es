"""Independent tests for the revised manuscript. Python 3.10+, standard library only."""
from random import Random
from itertools import combinations, product
from time import perf_counter
from statistics import median
from fractions import Fraction as F
import sys, platform

def tail(a,m):
    return sum(sorted(a,reverse=True)[:m])

class Tree:
    def __init__(self,keys):
        self.v=sorted(set(keys),reverse=True)
        self.r={x:i for i,x in enumerate(self.v)}
        self.n=1<<(len(self.v)-1).bit_length()
        self.c=[0]*(2*self.n)
        self.s=self.c.copy()
    def add(self,x,z):
        i=self.n+self.r[x]
        while i:
            self.c[i]+=z
            self.s[i]+=z*x
            i//=2

def select(a,b,t,k):
    i=j=1
    out=0
    while k:
        if not a.c[i]:
            if j>=b.n: return out+k*(b.v[j-b.n]+t)
            h=2*j
            if b.c[h]>=k: j=h
            else:
                out+=b.s[h]+t*b.c[h]; k-=b.c[h]; j=h+1
            continue
        if not b.c[j]:
            if i>=a.n: return out+k*a.v[i-a.n]
            h=2*i
            if a.c[h]>=k: i=h
            else:
                out+=a.s[h]; k-=a.c[h]; i=h+1
            continue
        if i>=a.n and j>=b.n:
            x,y=a.v[i-a.n],b.v[j-b.n]+t
            if x>=y: return out+k*y+min(k,a.c[i])*(x-y)
            return out+k*x+min(k,b.c[j])*(y-x)
        if i<a.n and not a.c[2*i]: i=2*i+1; continue
        if i<a.n and not a.c[2*i+1]: i=2*i; continue
        if j<b.n and not b.c[2*j]: j=2*j+1; continue
        if j<b.n and not b.c[2*j+1]: j=2*j; continue
        # Boundary keys between the first and second halves.
        # At a leaf the entire multiplicity is the first half.
        I=2*i if i<a.n else i
        J=2*j if j<b.n else j
        x=a.v[((I+1)<<(a.n.bit_length()-I.bit_length()))-a.n-1]
        y=b.v[((J+1)<<(b.n.bit_length()-J.bit_length()))-b.n-1]+t
        if i>=a.n and x<y:
            if k<=b.c[J]: j=J
            else: out+=b.s[J]+t*b.c[J]; k-=b.c[J]; j=J+1
        elif j>=b.n and y<x:
            if k<=a.c[I]: i=I
            else: out+=a.s[I]; k-=a.c[I]; i=I+1
        elif x>=y and j<b.n:
            if k<=a.c[I]+b.c[J]: j=J
            else: out+=a.s[I]; k-=a.c[I]; i=I+1 if i<a.n else 0
        else:
            if k<=a.c[I]+b.c[J]: i=I
            else: out+=b.s[J]+t*b.c[J]; k-=b.c[J]; j=J+1 if j<b.n else 0
    return out

def sweep(l,u,w,m):
    r=[y-z for y,z in zip(u,w)]
    lo=sorted(l,reverse=True)[m-1]; hi=sorted(r,reverse=True)[m-1]
    a=Tree(u+[x+z for x,z in zip(l,w)]); b=Tree(w)
    events=[]
    s=sum(l); h=len(l)
    for i,(x,y,z) in enumerate(zip(l,r,w)):
        events.extend([(x,0,i),(y,1,i)])
        a.add(x+z,1)
    ans=-1
    for t,end,i in sorted(events):
        if t>hi: break
        if not end:
            a.add(t+w[i],-1); b.add(w[i],1)
            s-=t; h-=1
        else:
            a.add(u[i],1); b.add(w[i],-1)
        if t>=lo: ans=max(ans,select(a,b,t,m)-s-(m-h)*t)
    return ans

def check():
    rng=Random(2512)
    for rep in range(3000):
        n=rng.randrange(1,10); m=rng.randint(1,n)
        l=[rng.randint(-8,8) for _ in range(n)]
        d=[rng.randint(0,15) for _ in l]
        u=[x+y for x,y in zip(l,d)]
        w=[rng.randint(0,y) for y in d]
        r=[y-z for y,z in zip(u,w)]
        corner=max(tail([a+b for a,b in zip(x,w)],m)-tail(x,m) for x in product(*zip(l,r)))
        sets=max(sum(u[i] for i in S)-tail([r[i] if i in S else l[i] for i in range(n)],m) for S in combinations(range(n),m))
        assert corner==sets==sweep(l,u,w,m),(l,u,w,m,corner,sets,sweep(l,u,w,m))
    print('3000 corner / set / sweep comparisons passed',flush=True)

def scale():
    for n in (1000,5000,20000,50000):
        times=[]
        for seed in range(5):
            rng=Random(seed)
            l=[rng.randint(-10**6,0) for _ in range(n)]
            u=[rng.randint(1,10**6) for _ in l]
            w=[rng.randint(1,y-x) for x,y in zip(l,u)]
            t=perf_counter(); value=sweep(l,u,w,n//2); times.append(perf_counter()-t)
        print(n, 'min median max seconds',min(times),median(times),max(times),flush=True)

if __name__=='__main__':
    print(sys.version,platform.machine())
    check()
    scale()

def menu_test():
    rng=Random(429)
    for case in range(300):
        n=rng.randint(2,6); m=rng.randint(1,n)
        l=[rng.randint(-5,4) for _ in range(n)]
        d=[rng.randint(1,10) for _ in l]; q=[rng.randint(1,5) for _ in l]
        t=sorted(l,reverse=True)[m-1]
        J=7; s=F(1,2)
        U=[[min(x+y,max(x,t)+F(y*z,z+j*s)) for j in range(J+1)] for x,y,z in zip(l,d,q)]
        def choices(n,h):
            if not n:
                yield ()
                return
            for j in range(h+1):
                for rest in choices(n-1,h-j): yield (j,)+rest
        brute=[None]*(J+1)
        for v in choices(n,J):
            h=sum(v); a=tail([row[j] for row,j in zip(U,v)],m)
            if brute[h] is None or a<brute[h]: brute[h]=a
        best=[None]*(J+1)
        for nu in set(sum(U,[])):
            D=[0]+[float('inf')]*J
            for row in U:
                R=[max(0,x-nu) for x in row]
                D=[min(D[h-j]+R[j] for j in range(h+1)) for h in range(J+1)]
            for h,x in enumerate(D):
                if best[h] is None or m*nu+x<best[h]: best[h]=m*nu+x
        assert best==brute
    print('300 rational menu comparisons passed (8 budgets each)')

if __name__=='__main__': menu_test()
