"""Finish an existing full run, retry missing workers, then audit all artifacts.

This supervisor never changes a plan or removes failed candidates. A bounded
retry exhaustion is recorded as needs_attention, never as a successful run.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from audit_rebuild import audit
from summarize_rebuild import summarize


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def process_matches(pid, script, run):
    path = Path('/proc') / str(pid)
    try:
        args = (path / 'cmdline').read_bytes().split(b'\0')
        cwd = (path / 'cwd').resolve()
    except (FileNotFoundError, ProcessLookupError):
        return False
    decoded = [arg.decode() for arg in args if arg]
    if not any(Path(arg).name == script for arg in decoded):
        return False
    for flag in ('--output', '--run'):
        if flag in decoded:
            target = Path(decoded[decoded.index(flag) + 1])
            if not target.is_absolute():
                target = cwd / target
            return target.resolve() == run.resolve()
    return False


def active_queue(run):
    for path in Path('/proc').iterdir():
        if path.name.isdigit() and process_matches(int(path.name), 'rebuild_benchmark.py', run):
            return int(path.name)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--wait-pid', type=int, required=True)
    parser.add_argument('--wait-monitor-pid', type=int)
    parser.add_argument('--max-retries', type=int, default=2)
    args = parser.parse_args()
    run = args.run.resolve()
    lock = (run / 'finish.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((run / 'resolved_plan.json').read_text())
    state_path = run / 'completion_status.json'

    def status(state, **details):
        value = dict(state=state, updated_utc=datetime.now(timezone.utc).isoformat(),
                     supervisor_pid=os.getpid(), **details)
        save(state_path, value)
        print(json.dumps(value), flush=True)

    status('waiting_for_initial_queue', queue_pid=args.wait_pid, max_retries=args.max_retries)
    while process_matches(args.wait_pid, 'rebuild_benchmark.py', run):
        time.sleep(30)
    if args.wait_monitor_pid:
        while process_matches(args.wait_monitor_pid, 'monitor_rebuild.py', run):
            time.sleep(10)
    for attempt in range(args.max_retries + 1):
        other = active_queue(run)
        if other:
            status('waiting_for_existing_queue', queue_pid=other)
            while process_matches(other, 'rebuild_benchmark.py', run):
                time.sleep(30)
        report = summarize(plan, run)
        if report['complete']:
            status('auditing', retry_passes=attempt)
            result = audit(plan, run)
            save(run / 'integrity_audit.json', result)
            status('complete' if result['passed'] else 'needs_attention', coverage=report['coverage'],
                   retry_passes=attempt, audit_passed=result['passed'],
                   errors=len(result['errors']), lp_warnings=len(result['lp_warnings']))
            return
        if attempt == args.max_retries:
            status('needs_attention', coverage=report['coverage'], retry_passes=attempt,
                   reason='Missing cells remain after bounded retries; no full benchmark conclusion accepted.')
            return
        status('retrying_missing_workers', retry_pass=attempt + 1, coverage=report['coverage'])
        env = dict(os.environ, OPENBLAS_NUM_THREADS=str(plan['cpu_threads']),
                   OMP_NUM_THREADS=str(plan['cpu_threads']), HF_HUB_ETAG_TIMEOUT='20', HF_HUB_DOWNLOAD_TIMEOUT='60')
        command = [sys.executable, '-u', str(Path(__file__).with_name('rebuild_benchmark.py')),
                   '--plan', str(run / 'resolved_plan.json'), '--output', str(run)]
        with (run / ('retry_%d.log' % (attempt + 1))).open('a') as stream:
            queue = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
            while queue.poll() is None:
                summarize(plan, run)
                time.sleep(30)
        status('retry_queue_exited', returncode=queue.returncode, retry_pass=attempt + 1)


if __name__ == '__main__':
    main()
