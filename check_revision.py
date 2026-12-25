"""Compare all original paper rows against the audited replay, with extended grid."""
import compare_with_paper as cmp
from pathlib import Path
import csv
root=Path('audit')
def read(name):
    return cmp.read(root/name)
for title,errors in [
('Structural tests',cmp.table2(read('suite1_theory_audit.csv'),read('table2_supplement.csv'))),
('Allocation',cmp.table3(read('table3.csv'))),
('Original PDE accounting',cmp.table4(read('suite2_pde_barrier_frtb.csv'))),
('Sensitivity with extended master time',cmp.table5(read('extended/suite4_sensitivity_grid.csv'))),
('Monte Carlo',cmp.table6(read('suite3_crn_exotic_mc.csv')))]:
    print(title,errors if errors else 'PASS')
    assert not errors
rows=read('replay/suite2_pde_barrier_frtb.csv')
original=read('suite2_pde_barrier_frtb.csv')
assert len(rows)==4
for a,b in zip(rows,original[1:],strict=True):
    for k in ('policy','scenarios_refined','refined_brackets_valid','actual_pde_node_steps','es_covered'):assert a[k]==b[k]
assert round(float(rows[-1]['model_work']))==349426
print('Requested-width PDE accounting PASS')
with open(root/'table4_v3.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=original[0].keys())
    w.writeheader();w.writerows([original[0]]+rows)
