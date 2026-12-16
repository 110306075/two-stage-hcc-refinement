#!/usr/bin/env python3
"""Capture the installed inference dependency closure, not an entire lab environment."""
import argparse
import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.markers import default_environment


def capture():
    env = default_environment()
    pending = [(Requirement(name), '') for name in ('hcc-refinement',)]
    visited = set()
    versions = {}
    while pending:
        req, extra = pending.pop()
        if req.marker and not req.marker.evaluate({**env, 'extra': extra}):
            continue
        if req.url:
            raise ValueError(f'Direct URL dependency is not supported: {req.name}')
        name = canonicalize_name(req.name)
        dist = md.distribution(name)
        if req.specifier and not req.specifier.contains(dist.version, prereleases=True):
            raise ValueError(f'{name}=={dist.version} does not satisfy {req.specifier}')
        if name != 'hcc-refinement':
            if dist.read_text('direct_url.json'):
                raise ValueError(f'{name} was installed from a direct URL or local source; review manually')
            versions[name] = dist.version
        for selected_extra in {''} | set(req.extras):
            key = (name, selected_extra)
            if key in visited:
                continue
            visited.add(key)
            pending.extend((Requirement(raw), selected_extra) for raw in (dist.requires or []))
    return versions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('requirements-runtime.lock'))
    args = p.parse_args()
    versions = capture()
    metadata = {'python': platform.python_version(), 'platform': sys.platform,
                'machine': platform.machine(), 'package': md.version('hcc-refinement'),
                'torch': versions.get('torch'), 'distribution_count': len(versions)}
    args.output.write_text('# Installed inference dependency closure; platform-specific, version pins only.\n' +
                           '# ' + json.dumps(metadata, sort_keys=True) + '\n' +
                           ''.join(f'{name}=={version}\n' for name, version in sorted(versions.items())))
    print(json.dumps(metadata, indent=2))
    print(f'Wrote {len(versions)} pins to {args.output}')


if __name__ == '__main__':
    main()
