"""Population likelihood sweep for fixed abundance and individual detection."""
from reproduce import *
from multiprocessing import Pool
p0=-np.expm1(-.94)
mu0=1+1/p0
def run(pair):
    t,l=pair
    r=fit(t,mu0,p0,l/mu0)
    return dict(shared=l,**r)
if __name__=="__main__":
    with Pool(7) as pool:
        rows=list(pool.imap(run,[(t,l/100) for t in (50,75) for l in sorted(set(range(80,161,2))|set(range(91,102)))]))
    save_csv('sharing.csv',rows)
