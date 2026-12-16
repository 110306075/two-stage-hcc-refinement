import json

import pytest
import torch

from hcc_refinement.profiling import DETAIL_FIELDS, MemoryMonitor, summarize_reports


def write_report(root, case, timing, fold=0):
    path = root / f'fold_{fold}' / 'reports' / f'{case}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(case_id=case, fold=fold, timing_seconds=timing)))


def test_profile_detailed(tmp_path):
    t = dict.fromkeys(DETAIL_FIELDS, 1.)
    t['end_to_end'] = 12.
    write_report(tmp_path, 'case1', t)
    write_report(tmp_path, 'case2', {k: 2*v for k,v in t.items()})
    result = summarize_reports(tmp_path)
    assert result['n_cases'] == 2
    assert result['metrics']['probability_decode']['mean_seconds'] == 1.5
    assert result['metrics']['unattributed']['mean_seconds'] == 1.5
    assert result['metrics']['end_to_end']['mean_seconds'] == 18.
    assert sum(m['share_percent'] for k,m in result['metrics'].items() if k != 'end_to_end') == pytest.approx(100.)


def test_profile_legacy_and_mixed(tmp_path):
    t = dict(components=.5, patches_and_scoring=.2, reconstruction=.3, end_to_end=5.)
    write_report(tmp_path, 'case1', t)
    assert summarize_reports(tmp_path)['metrics']['io_and_overhead']['mean_seconds'] == 4.
    write_report(tmp_path, 'case2', {**dict.fromkeys(DETAIL_FIELDS, 1.), 'end_to_end': 12.})
    with pytest.raises(ValueError, match='mix'):
        summarize_reports(tmp_path)


def test_cpu_memory_monitor():
    result = MemoryMonitor(torch.device('cpu')).summary()
    assert result['cuda_peak_allocated_mib'] is None
    assert result['cuda_peak_reserved_mib'] is None
    if result['process_peak_rss_mib'] is not None:
        assert result['process_peak_rss_mib'] > 0


@pytest.mark.parametrize("prefetch", [0, 1])
def test_profile_inference_cli(tmp_path, prefetch):
    sitk = pytest.importorskip('SimpleITK')
    import numpy as np
    from hcc_refinement.cli import parser

    inputs = tmp_path / 'images'
    predictions = tmp_path / 'predictions'
    bundle = tmp_path / 'bundle'
    output = tmp_path / 'outputs'
    for path in (inputs, predictions, bundle):
        path.mkdir()
    ct = np.zeros((8, 10, 12), dtype=np.float32)
    mask = np.zeros_like(ct, dtype=np.uint8)
    mask[2:4, 3:5, 4:6] = 2
    prob = np.where(mask == 2, .95, .1).astype(np.float32)
    sitk.WriteImage(sitk.GetImageFromArray(ct), str(inputs / 'case_0000.nii.gz'))
    sitk.WriteImage(sitk.GetImageFromArray(mask), str(predictions / 'case.nii.gz'))
    np.savez_compressed(predictions / 'case.npz', probabilities=np.stack((1-prob, np.zeros_like(prob), prob)))
    (bundle / 'stage1_thresholds.csv').write_text('outer_fold,tau_star\n0,0.88\n')
    (bundle / 'fold_results.csv').write_text('outer_fold,tau_original,selected_epoch,flip_gamma\n0,0.88,0,identity\n')
    (bundle / 'config.json').write_text(json.dumps(dict(band=.05, patch_shape=[16]*3, fov_mm=[32]*3, max_views=2)))
    import shutil
    shutil.copyfile(inputs / 'case_0000.nii.gz', inputs / 'case2_0000.nii.gz')
    for suffix in ('.nii.gz', '.npz'):
        shutil.copyfile(predictions / f'case{suffix}', predictions / f'case2{suffix}')
    args = parser().parse_args(['predict', '--images', str(inputs), '--predictions', str(predictions),
                                '--bundle', str(bundle), '--fold', '0', '--output', str(output), '--prefetch', str(prefetch)])
    args.func(args)
    summary = summarize_reports(output)
    assert summary['n_cases'] == 2
    assert summary['prefetch'] == prefetch
    assert summary['wall_cases_per_minute'] > 0
    assert 'probability_decode' in summary['metrics']
    assert 'stage1_export' in summary['metrics']
    assert json.loads((output/'run.json').read_text())['memory']['cuda_peak_allocated_mib'] is None
    for stage in ('stage1', 'stage2'):
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(output/stage/'case.nii.gz')))
        assert np.array_equal(arr, mask == 2)
        other = sitk.GetArrayFromImage(sitk.ReadImage(str(output/stage/'case2.nii.gz')))
        assert np.array_equal(other, arr)


def test_v020_profile_compatibility(tmp_path):
    from hcc_refinement.profiling import V020_FIELDS
    write_report(tmp_path, 'old', {**dict.fromkeys(V020_FIELDS, 1.), 'end_to_end': 12.})
    assert 'probability_reload_and_alignment' in summarize_reports(tmp_path)['metrics']
    write_report(tmp_path, 'new', {**dict.fromkeys(DETAIL_FIELDS, 1.), 'end_to_end': 12.})
    with pytest.raises(ValueError, match='mix'):
        summarize_reports(tmp_path)
