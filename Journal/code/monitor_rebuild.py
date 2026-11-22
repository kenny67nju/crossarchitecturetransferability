"""Update local run coverage while this specific Linux worker queue is alive."""
import argparse
import json
from pathlib import Path
import time
from summarize_rebuild import summarize

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--run',type=Path,required=True)
    args=p.parse_args();plan=json.loads((args.run/'resolved_plan.json').read_text())
    while True:
        summarize(plan,args.run)
        command=Path('/proc')/str(args.pid)/'cmdline'
        if not command.exists() or b'rebuild_benchmark.py' not in command.read_bytes():break
        time.sleep(60)
