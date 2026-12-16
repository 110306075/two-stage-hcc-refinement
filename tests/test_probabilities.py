import numpy as np
import pytest

from hcc_refinement.probabilities import extract_tumor_channel, validate_probabilities


@pytest.mark.parametrize('dtype', [np.float16, np.float32])
@pytest.mark.parametrize('reverse_axes', [False, True])
def test_channel_extraction(dtype, reverse_axes):
    shape = (5, 7, 9)
    raw = np.random.default_rng(42).random((3, *shape)).astype(dtype)
    source = raw.transpose(0, 3, 2, 1) if reverse_axes else raw
    validate_probabilities(source, shape)
    tumor = extract_tumor_channel(source, shape)
    np.testing.assert_array_equal(tumor, raw[2])
    assert tumor.dtype == raw.dtype
    assert tumor.flags.c_contiguous and not np.shares_memory(tumor, source)


def test_ambiguous_shape_prefers_native_axes():
    raw = np.random.default_rng(42).random((3, 5, 7, 5)).astype(np.float32)
    validate_probabilities(raw, (5, 7, 5))
    np.testing.assert_array_equal(extract_tumor_channel(raw, (5, 7, 5)), raw[2])


@pytest.mark.parametrize('value', [np.nan, np.inf, -0.1, 1.1])
@pytest.mark.parametrize('channel', [0, 1, 2])
def test_validation_covers_all_channels(value, channel):
    raw = np.zeros((3, 4, 5, 6), dtype=np.float32)
    raw[channel, -1, -1, -1] = value
    with pytest.raises(ValueError, match='Invalid probability'):
        validate_probabilities(raw, (4, 5, 6))


def test_invalid_shape():
    with pytest.raises(ValueError, match='three native-grid'):
        validate_probabilities(np.zeros((2, 4, 5, 6)), (4, 5, 6))


@pytest.mark.parametrize('reverse_axes', [False, True])
def test_single_decode_matches_reference(tmp_path, monkeypatch, reverse_axes):
    sitk = pytest.importorskip('SimpleITK')
    from hcc_refinement.components import load_probs
    from hcc_refinement.image_io import load_case
    shape = (5, 7, 9)
    seg = sitk.GetImageFromArray(np.zeros(shape, dtype=np.uint8))
    seg.SetSpacing((.7, 1.1, 2.3))
    seg.SetOrigin((3., 5., 7.))
    seg.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
    sp = tmp_path / 'seg.nii.gz'
    sitk.WriteImage(seg, str(sp))
    ref = sitk.ReadImage(str(sp))
    raw = np.random.default_rng(42).random((3, *shape)).astype(np.float16)
    pp = tmp_path / 'prob.npz'
    np.savez_compressed(pp, probabilities=raw.transpose(0, 3, 2, 1) if reverse_axes else raw)
    _, expected = load_probs(pp, sp, ref)
    loads, reads = [], []
    real_load, real_read = np.load, sitk.ReadImage
    def tracked_load(path, *args, **kwargs):
        loads.append(path)
        return real_load(path, *args, **kwargs)
    def tracked_read(path, *args, **kwargs):
        reads.append(path)
        return real_read(path, *args, **kwargs)
    monkeypatch.setattr(np, 'load', tracked_load)
    monkeypatch.setattr(sitk, 'ReadImage', tracked_read)
    ip = tmp_path / 'ct.nii.gz'
    sitk.WriteImage(seg, str(ip))
    timing = {}
    _, _, actual, _ = load_case(ip, sp, pp, timings=timing)
    np.testing.assert_array_equal(actual, expected)
    assert loads == [pp]
    assert reads == [str(sp), str(ip)]
    assert 'probability_extract_and_alignment' in timing
    assert 'probability_reload_and_alignment' not in timing
