"""Continuum certificate for coexistence. Run with certify.py in the same directory."""
from certify import *
t=75
def P(l):
    return law(t,val(l),B0,plus(val(U),prod(val(U-l),P0)))
G=[P(ratio(j,1000)) for j in range(940,951)]
A=ratio(22,100)
ref=law(t,ex(ratio(1748,1000)),ratio(33,100))
assert min(l for l,h in ref)>0
# Bound divergence to ref for all lambda by comparison with P at .94
# D(P_l||ref) = D(P_l||P_left)+E_l log(P_left/ref).
# First term <= 0.01^2 * (1/.94+75*.61^2/(exp(1)-1)/2) < .002.
# |d2 E f| <=40||f||_infinity, interpolation error <=5e-6||f||.
def err(v):return ceil(max(map(abs,v)),200000)
def upper(v):
    return max(sum((h if f>=0 else lo)*f for (lo,h),f in zip(p,v)) for p in G)//U+1+err(v)
def lower(v):
    return min(sum((lo if f>=0 else h)*f for (lo,h),f in zip(p,v)) for p in G)//U-err(v)
v=[logint(h)[1]-logint(a)[0] for (_,h),(a,_) in zip(G[0],ref)]
u=upper(v)+ratio(2,1000)
assert u<A
# Uniform compact bounds. Mean is fixed. Uniform all-zero mass <=exp(-75),
# mass at T bounded by expectation interpolation applied to its indicator.
mid=U-ex(-75*U)[1]-max(p[-1][1] for p in G)-ceil(U,200000)
assert mid>9*U//10 and binary(val(9*U//10),val(75*ex(-6*U)[1]))>A
assert ex(-75*U)[1]<U//100 and binary(val(U//100),ex(-U))>A
mean=(sum(k*l for k,(l,h) in enumerate(G[0]))//t,ceil(sum(k*h for k,(l,h) in enumerate(G[0])),t))
assert mean[0]>comp(ex(-ratio(6,10)))[1] and mean[1]<comp(ex(-5*U))[0]
assert min(binary(mean,comp(ex(-m))) for m in (ratio(6,10),5*U))>A
L=10*U
for j in range(500):
    v=[logint(U//100+U*max(0,k*500-(j+1)*t,j*t-k*500)**2//(t*500)**2)[0] for k in range(t+1)]
    L=min(L,lower(v))
var=ex(L-A)[0]-U//100
assert var>ceil(U,4*t)+ceil(400*U**2,361*54*ex(2*U)[0])
@lru_cache(None)
def gap(x,b):
    # Replacing actual log ratios by smaller constants before interpolation is safe.
    q=law(t,ex(x),b)
    return lower([logint(l)[0]-logint(h)[1] for (l,_),(_,h) in zip(ref,q)])
stack=[(0,4*U,U//100,6*U)]
norm=rev=pruned=0;low=10*U
while stack:
    x,y,a,b=stack.pop()
    if y<=ratio(96,100) and a>B0:
        rev+=1;continue
    if x>=ratio(98,100) and b<B0:
        norm+=1;continue
    X=ceil(ex(y)[1]*(y-x)**2,8*U**2)
    Y=ceil(t*U*(b-a)**2,8*a*a)
    if X+Y<2*U:
        h=min(gap(r,s) for r in (x,y) for s in (a,b))-X-Y
        if h>0:
            low=min(low,h);pruned+=1;continue
    assert min(y-x,b-a)>10
    if X>Y:
        w=(x+y)//2;stack.extend([(x,w,a,b),(w,y,a,b)])
    else:
        w=(a+b)//2;stack.extend([(x,y,a,w),(x,y,w,b)])
row=dict(T=t,left='0.94',right='0.95',KL_upper=ceil(u*10**8,U)/1e8,
    variance_lower=(var*10**8//U)/1e8,excluded=pruned,standard=norm,reversed=rev,
    vertices=gap.cache_info().misses,gap_lower=(low*10**8//U)/1e8)
print(row)
with open(Path(__file__).with_name('coexist.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader();w.writerow(row)
