"""Freeze official HF revisions and LFS hashes before using a public mirror."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import urllib.request


def inspect_repo(item):
    name, repo = item
    url = 'https://huggingface.co/api/models/' + repo + '?blobs=true'
    with urllib.request.urlopen(url, timeout=30) as response:
        metadata = json.load(response)
    files = {s['rfilename']: s for s in metadata['siblings']}
    selected = files['model.safetensors']
    return name, dict(repo_id=repo, revision=metadata['sha'], filename='model.safetensors',
                      size=selected['lfs']['size'], sha256=selected['lfs']['sha256'],
                      metadata_source=url)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    repos = {m['resolved']['name']: m['resolved']['config']['hf_hub_id'] for m in plan['models']
             if m['resolved']['factory'] == 'timm' and m['resolved']['config'].get('hf_hub_id')}
    records, errors = {}, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [(name, pool.submit(inspect_repo, (name, repo))) for name, repo in repos.items()]
        for name, future in futures:
            try:
                key, value = future.result()
                records[key] = value
            except Exception as exc:
                errors.append(dict(name=name, error=str(exc)))
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), endpoint='https://hf-mirror.com',
                  models=records, errors=errors)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(verified_repositories=len(records), errors=errors), indent=2))
