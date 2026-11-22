"""Pinned public mirror downloads, checked against official HF LFS SHA-256."""
import hashlib
from pathlib import Path
import re
import time
import urllib.request


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def validate_file(path, record):
    if Path(path).stat().st_size != record['size']:
        raise ValueError('mirror checkpoint size mismatch')
    if sha256_file(path) != record['sha256']:
        raise ValueError('mirror checkpoint SHA-256 mismatch')


def download_checkpoint(record, cache_dir, endpoint='https://hf-mirror.com', attempts=2):
    if not re.fullmatch(r'[0-9a-f]{40}', record['revision']):
        raise ValueError('a full immutable HF commit is required')
    if not re.fullmatch(r'[0-9a-f]{64}', record['sha256']):
        raise ValueError('an official full SHA-256 is required')
    if record['filename'] != 'model.safetensors':
        raise ValueError('only safetensors checkpoints are accepted')
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / (record['sha256'] + '.safetensors')
    url = endpoint.rstrip('/') + '/' + record['repo_id'] + '/resolve/' + record['revision'] + '/' + record['filename']
    transport = dict(method='pinned_hf_mirror', endpoint=endpoint, repo_id=record['repo_id'],
                     revision=record['revision'], filename=record['filename'],
                     sha256=record['sha256'], size=record['size'], metadata_source=record['metadata_source'])
    if destination.exists():
        validate_file(destination, record)
        return destination, dict(transport, cached=True)
    partial = destination.with_suffix('.partial')
    start = time.monotonic()
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'Journal-Rebuild/1.0'})
            # Public requests carry no account token. Verify bytes independently
            # of the mirror's headers, including silent truncated responses.
            with urllib.request.urlopen(request, timeout=30) as response, partial.open('wb') as stream:
                total = 0
                # Concurrent verified downloads share the server's bandwidth.
                # A 0.5 MiB/s per-file floor restarted healthy slow transfers;
                # allow 0.125 MiB/s and retain the 30-second stalled-read limit.
                deadline = time.monotonic() + max(900, record['size'] / (128 * 1024) + 120)
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > record['size']:
                        raise ValueError('mirror checkpoint exceeds official size')
                    stream.write(chunk)
                    if time.monotonic() > deadline:
                        raise TimeoutError('mirror download exceeded size-dependent deadline')
            validate_file(partial, record)
            partial.replace(destination)
            return destination, dict(transport, cached=False, seconds=time.monotonic() - start, attempts=attempt + 1)
        except Exception:
            partial.unlink(missing_ok=True)
            if attempt + 1 == attempts:
                raise


def validate_encoder(expected, state_hash, transform):
    if expected is None:
        return 'no_prior_encoder; official_file_hash_verified'
    if expected['encoder_state_sha256'] != state_hash:
        raise ValueError('mirror changed encoder tensors relative to the existing run')
    if expected['transform'] != transform:
        raise ValueError('mirror changed preprocessing relative to the existing run')
    return 'exact_prior_encoder_hash_and_transform_match'
