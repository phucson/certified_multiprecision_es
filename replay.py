"""Replay screened plans only. The original run separately checks unscreened work."""
import benchmark_v3 as f
import inspect
from pathlib import Path
output=Path('audit/replay')
output.mkdir(exist_ok=True,parents=True)
s=inspect.getsource(f.run_suite2_and_suite4_pde)
s=s[:s.index('    m_small =')]
s=s.replace('    results.append(execute_static_plan("Unscreened Uniform Width", w_unif, time.perf_counter() - ta))','    pass')
s=s.replace('lt_steps = max(1, results[3]', 'lt_steps = max(1, results[2]')
env=dict(vars(f))
exec(s,env)
env['run_suite2_and_suite4_pde'](2000,50,1,False,str(output))
