"""Validation and independent tumor-channel extraction for native-grid exports."""
import numpy as np


def validate_probabilities(raw: np.ndarray, shape: tuple[int, int, int]) -> None:
    if raw.ndim != 4 or raw.shape[0] != 3 or raw.shape[1:] not in (shape, shape[::-1]):
        raise ValueError('Expected three native-grid probability channels (zyx or xyz)')
    # Bound validation temporaries without skipping background or liver values.
    with np.nditer(raw, flags=['external_loop', 'buffered', 'zerosize_ok'],
                   op_flags=['readonly'], buffersize=1 << 20, order='C') as chunks:
        for chunk in chunks:
            if not np.isfinite(chunk).all() or np.any(chunk < 0) or np.any(chunk > 1):
                raise ValueError('Invalid probability tensor')


def extract_tumor_channel(raw: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Return an owned tumor array; native zyx wins when shape is ambiguous."""
    tumor = raw[2]
    if tumor.shape != shape:
        if tumor.shape != shape[::-1]:
            raise ValueError('Cannot align tumor probability channel')
        tumor = tumor.transpose(2, 1, 0)
    return np.array(tumor, copy=True, order='C')
