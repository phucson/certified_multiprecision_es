from pathlib import Path
def read(name):
    result={}
    for line in Path(name).read_text().splitlines():
        fields=line.split()
        if len(fields)==7 and fields[0] in ('overlap','partition','staggered') and fields[1].isdigit():
            group,seed,L,U,blocks,it,target=fields
            L,U=float(L),float(U)
            assert L<=U+1e-6 and U-L<=1e-3
            if target!='None':assert L-1e-6<=float(target)<=U+1e-6
            result[group,seed]=(L,U)
    assert len(result)==30
    return result
a,b=read('oa.txt'),read('disj.txt')
assert a.keys()==b.keys()
for k in a:
    assert max(a[k][0],b[k][0])<=min(a[k][1],b[k][1])+1e-6
print('All 30 numerical intervals overlap across the two formulations within 1e-6.')
print('Largest absolute gap',max(u-l for l,u in [*a.values(),*b.values()]))
