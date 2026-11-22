"""Audit and package the complete independent-reference experiment."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    lock=(a.run/'audit.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def status(state,**kw):
        (a.run/'finalization_status.json').write_text(json.dumps(dict(state=state,updated_utc=datetime.now(timezone.utc).isoformat(),**kw),indent=2)+'\n')
    status('waiting_for_24_models')
    while len(list(a.run.glob('*/complete.json')))!=24:
        state=json.loads((a.run/'status.json').read_text())
        if state['state']=='needs_attention':status('needs_attention',queue=state);return
        time.sleep(15)
    status('auditing')
    result=subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('audit_independent_reference.py')),'--source',str(a.source),'--run',str(a.run)])
    if result.returncode:status('needs_attention',reason='reference audit failed',returncode=result.returncode);return
    status('complete',models=24,alignment_cells=2016)
    with tarfile.open(a.run.parent/(a.run.name+'_results.tar.gz'),'w:gz') as tar:
        for path in a.run.rglob('*'):
            if path.is_file() and path.suffix in ['.json','.csv','.log']:tar.add(path,arcname=str(path.relative_to(a.run)))


if __name__=='__main__':main()
