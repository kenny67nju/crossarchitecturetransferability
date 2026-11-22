"""Temporarily hand off a sequential reference queue to three workers.

The original worker implementation, samples and output protocol are unchanged.
The current worker is reserved for its original parent; other model directories
are disjoint. Always resume the original parent to collect/retry remaining work.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser();p.add_argument('--parent',type=int,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--config',type=Path,required=True);a=p.parse_args()
    args=(Path('/proc')/str(a.parent)/'cmdline').read_bytes().split(b'\0')
    assert any(x.endswith(b'independent_reference.py') for x in args) and b'--worker' not in args
    state={}
    def resume(*_):
        try:os.kill(a.parent,signal.SIGCONT)
        except ProcessLookupError:pass
    signal.signal(signal.SIGTERM,lambda *x:(resume(),sys.exit(143)))
    signal.signal(signal.SIGINT,lambda *x:(resume(),sys.exit(130)))
    os.kill(a.parent,signal.SIGSTOP)
    try:
        reserved=json.loads((a.output/'status.json').read_text())['candidate']
        models=json.loads((a.source/'resolved_plan.json').read_text())['models']
        names=[m['candidate'] for m in models if 'VTAB' in m['pools'] and m['candidate']!=reserved and not (a.output/m['candidate']/'complete.json').exists()]
        state=dict(started_utc=datetime.now(timezone.utc).isoformat(),original_parent=a.parent,reserved_current_worker=reserved,workers=3,queued=names,completed=[],failed=[])
        def save():
            t=a.output/'parallel_execution.tmp';t.write_text(json.dumps(state,indent=2)+'\n');t.replace(a.output/'parallel_execution.json')
        save()
        def run(name):
            for attempt in range(2):
                with tempfile.TemporaryDirectory(prefix='journal-ref-parallel-',dir='/dev/shm') as tmp:
                    env=dict(os.environ,TORCH_HOME=tmp,HF_HOME=tmp,HF_TOKEN='',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
                    with (a.output/(name+'.log')).open('a') as log:
                        result=subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('independent_reference.py')),'--source',str(a.source.resolve()),'--output',str(a.output.resolve()),'--config',str(a.config.resolve()),'--worker',name],env=env,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode==0:return name,True
            return name,False
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(run,name) for name in names]
            for future in as_completed(futures):
                name,success=future.result();state['completed' if success else 'failed'].append(name);save();print(name,success,flush=True)
        state['finished_utc']=datetime.now(timezone.utc).isoformat();save()
    finally:resume()


if __name__=='__main__':main()
