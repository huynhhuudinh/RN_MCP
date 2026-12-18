"""Fix lambda=a=1, b0=0.94 across all survey lengths."""
from reproduce import fit, save_csv, np
b0=.94
p0=-np.expm1(-b0)
mu0=1+1/p0
c=1/mu0
rows=[]
for T in (2,7,20,50,75,100,200,400):
    r=fit(T,mu0,p0,c)
    if T==2:
        assert np.allclose([r['mu'],r['p']],[mu0/c,c*p0],atol=1e-6)
    print(T,r['mu'],r['p'],r['kl'],flush=True)
    rows.append(r)
save_csv('fixed_population.csv',rows)
