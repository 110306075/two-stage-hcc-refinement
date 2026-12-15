"""Compare emitted masks with original report artifacts; no data is modified."""
import argparse
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from hcc_refinement.components import same_sitk_grid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--new', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    args = p.parse_args()
    counts = []
    for stage, folder, suffix in [('stage1','nifti_R1a','_R1a'),('stage2','nifti_B2_reference','_B2_reference')]:
        files = sorted((args.new/stage).glob('*.nii.gz'))
        if not files:
            raise ValueError(f'No emitted {stage} masks')
        for f in files:
            cid=f.name[:-7]
            expected=sitk.ReadImage(str(args.reference/folder/f'{cid}{suffix}.nii.gz'))
            actual=sitk.ReadImage(str(f))
            if not same_sitk_grid(expected,actual) or not np.array_equal(sitk.GetArrayFromImage(expected),sitk.GetArrayFromImage(actual)):
                raise ValueError(f'{cid} {stage}: mask or grid differs')
        counts.append(len(files))
    if counts[0]!=counts[1]: raise ValueError('Stage counts differ')
    print(f'Verified {counts[0]} masks per stage; check all folds for complete coverage')

if __name__ == '__main__':
    main()
