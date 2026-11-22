"""Exercise actual pinned downloads and encoder checks without taking the GPU."""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import torch
from threadpoolctl import threadpool_limits


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--names', nargs='+', required=True)
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location('mirror_candidate_runner', args.runner)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    plan = json.loads(args.plan.read_text())
    results = []
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for name in args.names:
            resolved = next(m['resolved'] for m in plan['models'] if m['resolved']['name'] == name)
            start = time.monotonic()
            try:
                with tempfile.TemporaryDirectory(prefix='mirror_validation_', dir=args.output.parent) as cache:
                    with patch.dict(os.environ, TORCH_HOME=cache), patch.object(torch.nn.Module, 'cuda', lambda self: self):
                        model, transform, model_hash, transport = runner.make_model(resolved)
                    result = dict(name=name, passed=True, transport=transport,
                                  encoder_state_sha256=model_hash, seconds=time.monotonic() - start)
                    del model, transform
                    gc.collect()
            except Exception as exc:
                result = dict(name=name, passed=False, error=repr(exc), seconds=time.monotonic() - start)
            results.append(result)
            args.output.write_text(json.dumps(results, indent=2) + '\n')
            print(json.dumps(result), flush=True)
    raise SystemExit(0 if all(r['passed'] for r in results) else 1)
