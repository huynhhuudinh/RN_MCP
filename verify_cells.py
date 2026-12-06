"""Cross-check selected full-history KL values by high-precision inclusion-exclusion."""
import csv,math
import mpmath as mp
from pathlib import Path
with (Path(__file__).resolve().parent / 'results' / 'many_visits.csv').open() as stream:
 rows=list(csv.DictReader(stream))
for t in (2,7,75,100,400):
 mp.mp.dps=t+80
 def law(mu,p,c):
  z=[mp.exp(-mu*(c*(1-(1-p)**j)+(1-c)*j*p)) for j in range(t+1)]
  return [math.comb(t,k)*mp.fsum((-1)**j*math.comb(k,j)*z[t-k+j] for j in range(k+1)) for k in range(t+1)]
 for r in [v for v in rows if int(v['T'])==t]:
  pars=[mp.mpf(r[i]) for i in ('mu0','p0','c','mu','p')]
  y=law(*pars[:3]);q=law(*pars[3:],1)
  assert min(y)>0 and min(q)>0 and abs(sum(y)-1)<mp.mpf('1e-30')
  kl=mp.fsum(i*mp.log(i/j) for i,j in zip(y,q))
  err=abs(float(kl)-float(r['kl']))
  assert err < 1e-12
  print(t,r['h'],err,flush=True)
