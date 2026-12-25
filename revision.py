"""Generate the revision 3 PDE benchmark while retaining original results."""
from pathlib import Path
s=Path("instrumented.py").read_text()
def change(old,new):
    global s
    assert old in s
    s=s.replace(old,new)
change('w_batch = w_planB if remB <= remA else w_planA','w_batch = w_planB if extra(w_planB) <= extra(w_planA) else w_planA')
change('FINAL CHOICE original','FINAL COMPARISON realized')
change('    es_lo_ad, es_hi_ad =', '''    assert incremental_work(requested,d0,c_vec,1.)<=lt_out['ub']+1e-6
    print("REALIZED WIDTH DIAGNOSTIC",incremental_work(U_cur-L_cur,d0,c_vec,1.))
    np.savez(os.path.join(out_dir,'adaptive.npz'),l=l0,u=u0,c=c_vec,requested=requested,
             reference=w_lt,lower=L_cur,upper=U_cur,loss=true_losses,m=m,eps=eps)
    es_lo_ad, es_hi_ad =''')
change('"model_work": incremental_work(U_cur - L_cur, d0, c_vec, p=1.0)','"model_work": incremental_work(requested, d0, c_vec, p=1.0)')
change('    final_lb = min(ub_best, lb_global)','    final_lb = min(ub_best, lb_global)')
change('time_limit_per_iter=2.0','time_limit_per_iter=120.0')
change('p=1.0, max_iters=10, gap_tol=5e-4)','p=1.0, max_iters=10, gap_tol=5e-4, time_limit_per_iter=120.0)')
change('    for rep in range(int(os.getenv("START","0")),int(os.getenv("START","0"))+n_reps):','    for rep in range(n_reps):')
# Diagnostic assertions are specific to the audited market book.
Path("benchmark_v3.py").write_text(s)
