"""Independent high-precision Poisson-mixture calculation at the five witnesses.
This numerical check is separate from the integer proof in certify.py."""
from pathlib import Path
import csv,math,mpmath as mp
root=Path(__file__).parent
mp.mp.dps=85
def mix(t,lam,a,b):
    pmf=[mp.mpf('0')]*(t+1)
    w=mp.exp(-lam)
    coef=[math.comb(t,k) for k in range(t+1)]
    for n in range(190):
        e=mp.exp(-a-b*n)
        if not n and a==0:pmf[0]+=w
        else:
            base=w*e**t
            r=(1-e)/e
            for k in range(t+1):
                pmf[k]+=coef[k]*base
                base*=r
        w*=lam/(n+1)
    assert abs(sum(pmf)-1)<mp.mpf('1e-70')
    return pmf
rows=[]
with open(root/'certificate.csv') as f:
    for r in csv.DictReader(f):
        t=int(r['T']);l,x,b=map(mp.mpf,[r['lambda_true'],r['x'],r['b']])
        b0=mp.mpf('0.94');a=1+(1-l)*(1-mp.exp(-b0))
        P=mix(t,l,a,b0);Q=mix(t,mp.exp(x),0,b)
        d=sum(y*mp.log(y/z) for y,z in zip(P,Q))
        ub=mp.mpf(r['candidate_KL_upper'])
        assert 0<=ub-d<mp.mpf('1e-8')
        assert ub<mp.mpf(r['cut'])<mp.mpf(r['min_pruned_KL_lower'])
        rows.append(dict(T=t,lambda_true=str(l),direct_KL=mp.nstr(d,30),upper=str(ub)))
with open(root/'witness_check.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
