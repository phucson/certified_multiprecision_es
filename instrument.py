from pathlib import Path
s=Path('frtb_multiprecision_benchmark.py').read_text()
s=s.replace('    final_lb = min(ub_best, lb_global)','''    assert lb_global <= ub_best+1e-5
    assert exact_worst_width(l,u,w_full,m)[0] <= eps+1e-8
    final_lb = min(ub_best, lb_global)''')
s=s.replace('    def execute_static_plan','''    def check(label,L,U):
        good=(L<=true_losses+1e-9)&(U>=true_losses-1e-9)
        cutoff=np.sort(L[good])[-m]
        omitted=np.maximum(true_losses,U)[~good]
        print("CHECK",label,"misses",np.sum(~good),"empty",np.sum(L>U),"verified cutoff",cutoff,"largest omitted",np.max(omitted,initial=-np.inf),"IDs",np.where(~good)[0])
        assert np.all(omitted<=cutoff)
    check("pilot",l0,u0)
    def execute_static_plan''').replace('        d_realized =','        check(name,l_fin,u_fin)\n        d_realized =')
s=s.replace('    w_paid = d0.copy()', '    w_paid = d0.copy()\n    requested=d0.copy()').replace('            w_paid[i] = min(w_paid[i], nu - nl)','''            requested[i]=min(requested[i],w_batch[i])
            w_paid[i] = min(w_paid[i], nu - nl)''')
s=s.replace('            w_batch = w_planB if remB','''            def extra(w):
                query=np.where(w<d_cur-1e-11,w,requested)
                return incremental_work(np.minimum(requested,query),requested,c_vec,1.)
            print("FINAL CHOICE original",remA,remB,"requested",extra(w_planA),extra(w_planB))
            w_batch = w_planB if remB''')
s=s.replace('    es_lo_ad, es_hi_ad =','''    check("adaptive",L_cur,U_cur)
    print("PAID",incremental_work(requested,d0,c_vec,1.),"static",lt_out["ub"],"LB",lt_out["lb"],"cuts",lt_out["cuts"])
    es_lo_ad, es_hi_ad =''')
s=s.replace('    for rep in range(n_reps):','    for rep in range(int(os.getenv("START","0")),int(os.getenv("START","0"))+n_reps):')
i=s.index('    print(f"  Completed {n_reps}')
s=s[:i]+'''        for key,lo,hi,sim in [("uniform",lu_f,uu_f,sim_unif),("screened",lh_f,uh_f,sim_heur),("adaptive",L_ad,U_ad,sim_ad)]:
            assert np.all(np.isin(sim.k_cur,k_grid))
            print("CHECKMC",rep,key,int(np.sum(lo>hi)),int(np.sum(sim.k_cur==k_grid[-1])),(tail_m(hi,m)-tail_m(lo,m))/m,flush=True)
        print("ROW",rep,*[str(stats[name]["paths"][-1])+","+str(stats[name]["width"][-1])+","+str(stats[name]["covered"][-1]) for name in policy_names],flush=True)
''' +s[i:]
Path('instrumented.py').write_text(s)
i=s.index('        sim_heur.advance_to(np.where(ref_h_mask')
j=s.index('        es_lo_h, es_hi_h',i)
s=s[:i]+'''        first_h=np.where(ref_h_mask, eb_required_k_on_grid(s0_c,B_span,w_heur,L_eb,k_grid),k_pilot)
        if np.array_equal(first_h,sim_unif.k_cur) and es_hi_u-es_lo_u<=eps_target and np.array_equal(first_h,eb_required_k_on_grid(s0_c,B_span,w_unif,L_eb,k_grid)):
            sim_heur=sim_unif
            lh_f,uh_f=lu_f,uu_f
        else:
''' + ''.join('    '+line for line in s[i:j].splitlines(True))+s[j:]
Path('instrumented.py').write_text(s)
