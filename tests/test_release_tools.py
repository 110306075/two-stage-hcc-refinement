import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('check_coverage', Path(__file__).resolve().parents[1] / 'scripts' / 'check_coverage.py')
coverage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coverage)


def test_complete_coverage(tmp_path):
    root, preds = tmp_path / 'outputs', tmp_path / 'predictions'
    for fold in range(5):
        out = root / f'fold_{fold}'
        val = preds / f'fold_{fold}' / 'validation'
        val.mkdir(parents=True)
        cid = f'case{fold}'
        (val / f'{cid}.npz').touch()
        for stage in ('stage1', 'stage2', 'reports'):
            (out / stage).mkdir(parents=True)
        for stage in ('stage1', 'stage2'):
            (out / stage / f'{cid}.nii.gz').touch()
        report = dict(case_id=cid, fold=fold, software_version='1.0.0rc1', prefetch=1, components=[{}])
        (out / 'reports' / f'{cid}.json').write_text(json.dumps(report))
        (out / 'run.json').write_text(json.dumps(dict(software_version='1.0.0rc1', prefetch=1, n_cases=1)))
    assert coverage.check(root, preds, '1.0.0rc1', 1, 5, 5) == (5, 5)
    (root / 'fold_2' / 'stage2' / 'case2.nii.gz').unlink()
    with pytest.raises(ValueError, match='stage2 mask coverage'):
        coverage.check(root, preds, '1.0.0rc1', 1, 5, 5)


def test_dependency_closure_excludes_optional_and_unrelated(monkeypatch):
    spec = importlib.util.spec_from_file_location('capture_runtime_lock', Path(__file__).resolve().parents[1] / 'scripts' / 'capture_runtime_lock.py')
    lock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lock)

    class Dist:
        def __init__(self, version, requires=()):
            self.version = version
            self.requires = requires

        def read_text(self, name):
            return None

    dists = {
        'hcc-refinement': Dist('1.0.0rc1', ['numpy>=1.26', 'torch[feature]>=2.5', 'pytest; extra == "dev"']),
        'numpy': Dist('2.0.0'),
        'torch': Dist('2.5.1+cu121', ['filelock', 'extra-package; extra == "feature"']),
        'filelock': Dist('3.1.0'),
        'extra-package': Dist('1.0.0'),
    }
    monkeypatch.setattr(lock.md, 'distribution', dists.__getitem__)
    assert lock.capture() == {'numpy': '2.0.0', 'torch': '2.5.1+cu121', 'filelock': '3.1.0', 'extra-package': '1.0.0'}
