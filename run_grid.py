"""Independent sensitivity rerun using the original pilot and larger time budget."""
from pathlib import Path
import os
import instrumented as f
import inspect
import numpy as np

def main():
    dest=Path('audit/extended')
    dest.mkdir(exist_ok=True,parents=True)
    source=inspect.getsource(f.run_suite2_and_suite4_pde)
    i=source.index('    def check(')
    j=source.index('    m_small =')
    source=source[:i]+source[j:source.index('    meta =')]+ '    return sweep_rows\n'
    source=source.replace('time_limit_per_iter=2.0','time_limit_per_iter=120.0')
    orig=f.solve_lt_mioa
    def save(*args,**kw):
        out=orig(*args,**kw)
        l,u,c,m,eps=args[:5]
        wm=f.exact_worst_width(l,u,out['w'],m)[0]
        print("BOUND",m,eps,kw['p'],out['lb'],out['ub'],wm,wm-eps,flush=True)
        np.savez(dest/f"plan_{m}_{eps}_{kw['p']}.npz",l=l,u=u,c=c,m=m,eps=eps,p=kw['p'],w=out['w'],lb=out['lb'],ub=out['ub'])
        return out
    env=dict(vars(f),solve_lt_mioa=save)
    exec(source,env)
    env['run_suite2_and_suite4_pde'](2000,50,1,False,str(dest))
if __name__=='__main__':main()
