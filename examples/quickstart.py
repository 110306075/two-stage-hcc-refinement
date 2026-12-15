"""Run the real inference pipeline on synthetic volumes and untrained weights."""
import numpy as np
import torch
from hcc_refinement.bundle import ModelBundle
from hcc_refinement.model import ComponentReferenceResNet
from hcc_refinement.pipeline import RefinementPipeline


def main():
    torch.set_num_threads(2)
    model = ComponentReferenceResNet(width=3)
    bundle = ModelBundle(0, .88, .05, .25, False, (32,32,32), (32.,32.,32.),
                         2, 2, .02, 100, model)
    ct = np.zeros((32,32,32), dtype=np.float32)
    probability = np.zeros_like(ct)
    probability[3:8,3:8,3:8] = .86
    probability[15:22,15:22,15:22] = .95
    mask = probability > 0
    result = RefinementPipeline(bundle).predict_arrays(ct, mask, probability, (1.,1.,1.))
    print('Synthetic smoke test (untrained model; not a performance result)')
    print(result.decisions)


if __name__ == '__main__':
    main()
