"""Numerical illustration of the transition. Sign certification is separate."""
from reproduce import *
from sweep import p0,mu0
def compare(l):
    d=BinomialMixture(75)
    z=d.evaluate(l,.94,1+(1-l)*p0);w=np.exp(z)
    def f(v):
        u,g=d.evaluate(*np.exp(v),gradient=True)
        return w@(z-u),-g@w
    r=dict(shared=l,c=l/mu0)
    for name,x,b in [('conventional',1.748,.33),('reversed',.681,.995)]:
        opt=minimize(f,[x,np.log(b)],jac=True,method='L-BFGS-B',bounds=BOUNDS,
            options=dict(gtol=1.e-10,ftol=1.e-15,maxls=50))
        m,bb=np.exp(opt.x)
        assert max(abs(opt.jac))<1e-6
        assert (m<mu0)==(bb>.94)==(name=='reversed')
        r[name+'_mu']=m;r[name+'_p']=-np.expm1(-bb);r[name+'_KL']=opt.fun
    r['difference']=r['reversed_KL']-r['conventional_KL']
    return r
if __name__=='__main__':
    rows=[compare(j/10000) for j in range(9400,9501,2)]
    save_csv('branches.csv',rows)
    for i,j in zip(rows,rows[1:]):
        if i['difference']*j['difference']<=0:print(i,j)
