import csv
import json
import numpy as np
import pytest
import torch
from hcc_refinement.bundle import ModelBundle
from hcc_refinement.model import ComponentReferenceResNet
from hcc_refinement.pipeline import RefinementPipeline
from hcc_refinement.policy import component_decision
from hcc_refinement.dataset import PatchData
from hcc_refinement.patches import component_views, scalar_inputs
from scipy import ndimage as ndi


def test_policy():
    assert component_decision(.86, .88, .5, .05, .25) == (False, True, True)
    assert component_decision(.9, .88, -.5, .05, .25) == (True, True, False)
    assert component_decision(.7, .88, 2., .05, 0.) == (False, False, False)
    assert component_decision(.86, .88, .1, .05, .25) == (False, True, False)
    assert component_decision(.86, .88, .5, .05, .25, True) == (False, True, False)


def bundle(model=None):
    return ModelBundle(0, .88, .05, .25, model is None, (16,16,16), (32.,32.,32.), 2, 2, .02, 1, model)


def sample():
    mask = np.zeros((24,24,24), bool)
    mask[3:6,3:6,3:6] = True
    mask[12:16,12:16,12:16] = True
    p = np.zeros(mask.shape, np.float32)
    p[3:6,3:6,3:6] = .86
    p[12:16,12:16,12:16] = .95
    return np.zeros_like(p), mask, p


def test_identity_and_empty():
    ct, mask, p = sample()
    pipe = RefinementPipeline(bundle())
    result = pipe.predict_arrays(ct,mask,p,(1.,1.,1.))
    assert result.stage1_mask.sum() == 64
    assert np.array_equal(result.stage1_mask, result.stage2_mask)
    assert pipe.predict_arrays(ct, np.zeros_like(mask),p,(1.,1.,1.)).decisions == []
    with pytest.raises(ValueError):
        pipe.predict_arrays(ct, mask, p, (0.,1.,1.))


def test_model_can_rescue_original_component():
    torch.set_num_threads(1)
    model = ComponentReferenceResNet(width=3)
    model.head[-1].bias.data.fill_(2.)
    ct, mask, p = sample()
    result = RefinementPipeline(bundle(model)).predict_arrays(ct,mask,p,(1.,1.,1.))
    assert result.stage1_mask.sum() == 64
    assert result.stage2_mask.sum() == 91
    assert not np.any(result.stage2_mask & ~mask)
    assert result.decisions[0]['flipped'] == 1


def test_cached_and_live_dataset_equal(tmp_path):
    ct, mask, p = sample()
    lab, _ = ndi.label(mask, np.ones((3,3,3)))
    spacing = np.ones(3,dtype=np.float32)
    counts = {i:int((lab==i).sum()) for i in (1,2)}
    lut = np.array([0,.86,.95],dtype=np.float32)
    records, cache = [], {}
    for i in (1,2):
        coord = np.argwhere(lab==i)
        views = component_views(ct,p,lab,i,spacing,(16,16,16),(32,32,32),2,coord)
        scalar = scalar_inputs(i,coord,spacing,counts)
        path = tmp_path/f'{i}.npz'
        np.savez(path,views=views,scalar=scalar,other_mean_lut=lut)
        records.append(dict(case_id='x',patient_id='x',fold=0,cc_id=i,mean_prob=float(lut[i]),n_vox=counts[i],path=path))
        cache[i]=(views,scalar,lut)
    a=PatchData(records,.88,None,2,min_reference_voxels=1)
    b=PatchData(records,.88,None,2,min_reference_voxels=1,view_loader=lambda r:cache[r['cc_id']])
    for i in range(2):
        for key,value in a[i].items():
            assert torch.equal(value,b[i][key]) if torch.is_tensor(value) else value==b[i][key]


def test_bundle_load(tmp_path):
    (tmp_path/'models').mkdir()
    (tmp_path/'r1_thresholds.csv').write_text('outer_fold,tau_star\n0,0.88\n')
    (tmp_path/'fold_results.csv').write_text('outer_fold,tau_original,selected_epoch,flip_gamma\n0,0.88,2,0.25\n')
    (tmp_path/'config.json').write_text(json.dumps(dict(band=.05,patch_shape=[16]*3,fov_mm=[32]*3,max_views=2)))
    model=ComponentReferenceResNet(width=3)
    torch.save(dict(architecture='ComponentReferenceResNet',fold=0,tau=.88,band=.05,epochs=2,num_scalars=7,spatial_channels=4,width=3,residual_limit=3.,reference_temperature=.25,max_refs=2,min_reference_margin=.02,min_reference_voxels=1,model_state_dict=model.state_dict()),tmp_path/'models/outer_0.pt')
    b=ModelBundle.load(tmp_path,0)
    assert b.gamma==.25 and not b.identity
    (tmp_path/'r1_thresholds.csv').write_text('outer_fold,tau_star\n0,0.89\n')
    with pytest.raises(ValueError): ModelBundle.load(tmp_path,0)


def test_nifti_roundtrip(tmp_path):
    sitk=pytest.importorskip('SimpleITK')
    from hcc_refinement.image_io import save_mask,load_case
    ct, mask,p=sample()
    image=sitk.GetImageFromArray(ct);image.SetSpacing((.7,.8,2.));image.SetOrigin((3.,5.,7.))
    ip=tmp_path/'ct.nii.gz';sitk.WriteImage(image,str(ip))
    seg=sitk.GetImageFromArray(mask.astype(np.uint8)*2);seg.CopyInformation(image)
    sp=tmp_path/'seg.nii.gz';sitk.WriteImage(seg,str(sp))
    pp=tmp_path/'prob.npz';np.savez(pp,probabilities=np.stack([1-p,np.zeros_like(p),p]))
    timing = {}
    ct2,m,p2,ref=load_case(ip,sp,pp,timings=timing)
    from hcc_refinement.profiling import DETAIL_FIELDS
    assert set(DETAIL_FIELDS[:6]) <= timing.keys()
    assert all(v >= 0 for v in timing.values())
    assert np.array_equal(mask,m) and np.allclose(p,p2)
    out=tmp_path/'output.nii.gz';save_mask(out,m,ref)
    assert sitk.ReadImage(str(out)).GetOrigin()==ref.GetOrigin()


def test_stage_names_and_legacy_verification(tmp_path):
    from hcc_refinement.cli import parser
    ct, mask, p = sample()
    result = RefinementPipeline(bundle()).predict_arrays(ct, mask, p, (1., 1., 1.))
    rows = result.decisions
    assert {'stage1_keep', 'stage2_keep', 'stage2_score'} <= rows[0].keys()
    assert not {'R1a_keep', 'B2_keep', 'B2_score'} & rows[0].keys()
    reference = tmp_path / 'original.csv'
    with reference.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['case_id', 'outer_fold', 'cc_id', 'original_mean_prob',
                                                     'R1a_keep', 'B2_keep', 'B2_score', 'near_band', 'flipped'])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(case_id='case', outer_fold=0, cc_id=row['cc_id'],
                                 original_mean_prob=row['original_mean_prob'], R1a_keep=row['stage1_keep'],
                                 B2_keep=row['stage2_keep'], B2_score=row['stage2_score'],
                                 near_band=row['near_band'], flipped=row['flipped']))
    reports = tmp_path / 'reports'
    reports.mkdir()
    (reports / 'case.json').write_text(json.dumps(dict(case_id='case', fold=0, components=rows)))
    args = parser().parse_args(['verify-oof', '--reference', str(reference), '--reports', str(reports), '--fold', '0'])
    args.func(args)
    rows[0]['stage1_keep'] ^= 1
    (reports / 'case.json').write_text(json.dumps(dict(case_id='case', fold=0, components=rows)))
    with pytest.raises(ValueError, match='stage1_keep mismatch'):
        args.func(args)


def test_pack_model_stage_names(tmp_path):
    from hcc_refinement.cli import parser
    original = tmp_path / 'original'
    original.mkdir()
    (original / 'summary.json').write_text(json.dumps({'band': .05}))
    (original / 'fold_results.csv').write_text('outer_fold,tau_original,selected_epoch,flip_gamma\n0,0.88,0,identity\n')
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(dict(patch_shape=[16]*3, fov_mm=[32]*3, max_views=2)))
    thresholds = tmp_path / 'r1_thresholds.csv'
    thresholds.write_text('outer_fold,tau_star\n0,0.88\n')
    for i, flag in enumerate(['--stage2-dir', '--b2-dir']):
        out = tmp_path / f'bundle_{i}'
        args = parser().parse_args(['pack-model', flag, str(original), '--thresholds', str(thresholds),
                                    '--cache-config', str(config), '--output', str(out)])
        args.func(args)
        assert (out / 'stage1_thresholds.csv').exists()
        assert ModelBundle.load(out, 0).identity
