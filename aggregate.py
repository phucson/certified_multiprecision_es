from pathlib import Path
import csv
import numpy as np
root=Path('audit')
records={}; checks={}
names=[r['policy'] for r in csv.DictReader(open('paper_tables/table7.csv'))]
for path in root.glob('mc*/log'):
    for line in path.read_text().splitlines():
        v=line.split()
        if not v:continue
        if v[0]=='ROW':
            assert int(v[1]) not in records
            records[int(v[1])]=[list(map(float,x.split(','))) for x in v[2:]]
        if v[0]=='CHECKMC':
            assert (int(v[1]),v[2]) not in checks
            checks[int(v[1]),v[2]]=list(map(float,v[3:]))
print('Replications',len(records),'checks',len(checks))
assert set(records)==set(range(400)) and len(checks)==1200
data=np.array([records[i] for i in range(400)])
assert data.shape==(400,5,3)
with open(root/'suite3_crn_exotic_mc.csv','w') as f:
    out=csv.writer(f)
    out.writerow('policy mean_total_paths mean_stage2_paths rel_paths_vs_screened mean_interval_width empirical_coverage_pct'.split())
    for j,name in enumerate(names):
        P,W,C=data[:,j,:].mean(axis=0)
        out.writerow([name,round(P),round(P-128000),round(P/data[:,3,0].mean(),3),round(W,4),round(100*C,2)])
        print(name,P,W,C,'max width',data[:,j,1].max(),'coverage count',int(data[:,j,2].sum()))
x=data[:,3,0];y=data[:,4,0]
r=y.mean()/x.mean()
se=(y-r*x).std(ddof=1)/np.sqrt(len(x))/x.mean()
print('static / adaptive',1/r,'saving',1-r,'paired delta-method MCSE',se,'95% normal interval',1-r-1.96*se,1-r+1.96*se)
for j,name in enumerate(['uniform','screened','adaptive']):
    a=np.array([checks[i,name] for i in range(400)])
    assert np.allclose(a[:,2],data[:,j+2,1],rtol=0,atol=1e-10)
    print(name,'empty final intervals',sum(a[:,0]),'final rung scenario counts',sum(a[:,1]),'unmet targets',sum(a[:,2]>.35+1e-12))
