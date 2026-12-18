"""Finite-design KL certificate. Only the Python standard library is required.
Run python certify.py (without -O). All bounds use exact fixed-point integers.
Transcendental calls use correctly rounded Decimal.exp / Decimal.ln.
"""
import csv, math
from decimal import Decimal, getcontext, ROUND_HALF_EVEN
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
if not __debug__: raise RuntimeError('Assertions are required')
N=85
U=10**N
def setup():
    getcontext().prec=110
    getcontext().rounding=ROUND_HALF_EVEN
setup()
def ratio(a,b=1):
    assert a*U%b==0
    return a*U//b
def ceil(a,b):return -((-a)//b)
def trans(x,fun):
    # The input and decimal scaling are exact. All outputs have magnitude <1000,
    # so 110-digit correct rounding errs by <10^-106, far below one grid unit.
    assert abs(x)<1000*U
    y=fun(Decimal(x).scaleb(-N))
    assert y.is_finite() and abs(y)<1000
    z=int(y.scaleb(N))
    return z-2,z+2
@lru_cache(maxsize=None)
def logint(x):
    assert x>0
    return trans(x,Decimal.ln)
@lru_cache(maxsize=20000)
def ex(x):
    return trans(x,Decimal.exp)
def prod(A,B):
    lo,hi=A;l,h=B
    t=(lo*l,lo*h,hi*l,hi*h)
    return min(t)//U,ceil(max(t),U)
def plus(A,B):return A[0]+B[0],A[1]+B[1]
def minus(A,B):return A[0]-B[1],A[1]-B[0]
def expI(A):return ex(A[0])[0],ex(A[1])[1]
def lnI(A):return logint(A[0])[0],logint(A[1])[1]
def val(x):return x,x
def comp(A):return U-A[1],U-A[0]
def binary(P,Q):
    return sum(prod(a,minus(lnI(a),lnI(b)))[0] for a,b in [(P,Q),(comp(P),comp(Q))])
@lru_cache(None)
def coeff(t):
    return [[math.comb(t,k)*(-1)**i*math.comb(k,i) for i in range(k+1)] for k in range(t+1)]
def law(t,L,b,A=(0,0)):
    z=[val(U)]
    for j in range(1,t+1):
        s=prod(L,comp(ex(-j*b)))
        z.append(expI((-j*A[1]-s[1],-j*A[0]-s[0])))
    out=[]
    for k,row in enumerate(coeff(t)):
        a=h=0
        for i,v in enumerate(row):
            lo,hi=z[t-k+i]
            a+=v*(lo if v>0 else hi)
            h+=v*(hi if v>0 else lo)
        assert h>0 and a<=U
        out.append((max(0,a),min(U,h)))
    assert sum(x for x,y in out)<=U<=sum(y for x,y in out)
    return out
B0=ratio(94,100)
P0=comp(ex(-B0))
def feasible(t,P,A):
    # Exclude mu<=1, m=mu*p outside (.6,5), b>=6, then mu>=exp(4).
    mean=(sum(k*a for k,(a,b) in enumerate(P))//t,ceil(sum(k*b for k,(a,b) in enumerate(P)),t))
    assert mean[0]>comp(ex(-ratio(6,10)))[1] and mean[1]<comp(ex(-5*U))[0]
    assert min(binary(mean,comp(ex(-m))) for m in (ratio(6,10),5*U))>A
    assert P[0][1]<ex(-U)[0] and binary(P[0],ex(-U))>A
    mid=comp(plus(P[0],P[-1]))
    bound=val(t*ex(-6*U)[1])
    assert mid[0]>bound[0] and binary(mid,bound)>A
    assert ex(4*U)[0]>54*U and ex(96*U//100)[1]<U+U*U//P0[1] and ex(98*U//100)[0]>U+ceil(U*U,P0[0])
    assert ratio(1,100)*55<ratio(6,10) and ex(4*U)[1]<55*U
    # Dual KL bound on variance, with g=(K/T-y)^2+.01 and y in [0,1].
    grid=500
    L=10*U
    for j in range(grid):
        total=0
        for k,(lo,hi) in enumerate(P):
            dist=max(0,k*grid-(j+1)*t,j*t-k*grid)
            v=U//100+U*dist**2//(t*grid)**2
            total+=prod((lo,hi),val(logint(v)[0]))[0]
        L=min(L,total)
    lower=ex(L-A)[0]-U//100
    upper=ceil(U,4*t)+ceil(400*U**2,361*54*ex(2*U)[0])
    assert lower>upper
    return lower,upper
# lambda in 1e-4 units, x and b in 1e-6, cut in 1e-6
cases=[(50,10000,1671000,359000,140000),
       (75,9410,1747884,329345,212285),
       (75,9412,675524,999072,212230),
       (75,10000,714000,970000,188500),
       (75,15000,1060000,730000,115000)]
def run(case):
    setup()
    t,l,xc,bc,cut=case
    L=ratio(l,10000);B=ratio(cut,1000000)
    P=law(t,val(L),B0,plus(val(U),prod(val(U-L),P0)))
    assert min(a for a,b in P)>0
    floor,cap=feasible(t,P,B)
    truth=[lnI(p) for p in P]
    @lru_cache(None)
    def kl(x,b,upper=False):
        Q=law(t,ex(x),b)
        if upper:assert min(a for a,h in Q)>0
        i=int(upper)
        return sum(prod(p,val(z[i]-logint(q[1-i])[1-i]))[i] for p,z,q in zip(P,truth,Q))
    offer=kl(ratio(xc,1000000),ratio(bc,1000000),True)
    assert offer<B
    rev=(t,l) in [(75,9412),(75,10000)]
    # Each tuple is [left,right] x [bottom,top], allowing shared endpoints.
    stack=[(0,4*U,U//100,6*U)]
    inside=out=0;lowest=10*U
    while stack:
        x,y,a,b=stack.pop()
        ok=(y<=ratio(96,100) and a>B0) if rev else (x>=ratio(98,100) and b<B0)
        if ok:
            inside+=1;continue
        X=ceil(ex(y)[1]*(y-x)**2,8*U**2)
        Y=ceil(t*U*(b-a)**2,8*a*a)
        if X+Y<2*U:
            lower=min(kl(r,s) for r in (x,y) for s in (a,b))-X-Y
            if lower>B:
                out+=1;lowest=min(lowest,lower);continue
        assert min(y-x,b-a)>10
        if X>Y:
            w=(x+y)//2
            stack.extend([(x,w,a,b),(w,y,a,b)])
        else:
            w=(a+b)//2
            stack.extend([(x,y,a,w),(x,y,w,b)])
    def fmt(x,up=False):
        z=ceil(x*10**8,U) if up else x*10**8//U
        return str(Decimal(z).scaleb(-8))
    return dict(T=t,lambda_true=fmt(L),x=fmt(ratio(xc,1000000)),b=fmt(ratio(bc,1000000)),
            candidate_KL_upper=fmt(offer,True),cut=fmt(B),min_pruned_KL_lower=fmt(lowest),
            var_lower=fmt(floor),var_upper=fmt(cap,True),excluded=out,sign_boxes=inside,
            vertices=kl.cache_info().misses-1,signs='down/up' if rev else 'up/down')
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(run,cases))
    for r in rows:print(r)
    with open(Path(__file__).with_name('certificate.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
