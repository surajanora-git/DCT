"""
wavelet.py — All 8 wavelet families from the paper
Paper: Ahmad et al., Alexandria Engineering Journal 2022

Wavelet families tested:
  Orthogonal  : Haar, db4, sym4, coif2
  Biorthogonal: bior2.2, bior3.7, rbio2.2, rbio3.7

Uses scipy convolution — no pywt needed.
"""
import numpy as np
from scipy.signal import convolve

# ── Filter bank coefficients (decomposition lowpass + highpass) ───────────────
# Source: Mallat wavelet theory + Chui (1993) as cited in paper
FILTERS = {
    'haar': (
        [0.7071067811865476,  0.7071067811865476],
        [-0.7071067811865476, 0.7071067811865476]
    ),
    'db4': (
        [-0.010597401784997278, 0.032883011666982945, 0.030841381835986965,
         -0.18703481171888114,   0.02798376941698385, 0.6308807679295904,
         -0.7148465705525415,    0.23037781330885523],
        [-0.23037781330885523,  -0.7148465705525415,  0.6308807679295904,
          0.02798376941698385,   0.18703481171888114, 0.030841381835986965,
         -0.032883011666982945, -0.010597401784997278]
    ),
    'sym4': (
        [-0.07576571478927333, -0.02963552764599851,
          0.49761866763201545,  0.8037387518059161,
          0.29785779560527736, -0.09921954357684722,
         -0.012603967262037833, 0.032223100604042702],
        [-0.032223100604042702,-0.012603967262037833,
          0.09921954357684722,  0.29785779560527736,
         -0.8037387518059161,   0.49761866763201545,
          0.02963552764599851, -0.07576571478927333]
    ),
    'coif2': (
        [-0.0007205494453645122, -0.0018232088707029932,
          0.0056114348193944995,  0.023680171946334084,
         -0.059434418646457015,  -0.07666711714797041,
          0.41700518442169254,    0.8127236354455423,
          0.3861100668229939,    -0.06737255472196302,
         -0.04160595020176077,    0.016552066622021615],
        [-0.016552066622021615, -0.04160595020176077,
          0.06737255472196302,   0.3861100668229939,
         -0.8127236354455423,    0.41700518442169254,
          0.07666711714797041,  -0.059434418646457015,
         -0.023680171946334084,  0.0056114348193944995,
          0.0018232088707029932,-0.0007205494453645122]
    ),
    'bior2.2': (
        [0.0, 0.17677669529663689, 0.35355339059327379,
         0.17677669529663689, 0.0],
        [-0.35355339059327379,  0.70710678118654757,
         -0.35355339059327379, 0.0, 0.0]
    ),
    'bior3.7': (
        [0.0, 0.0, 0.0, 0.0,
         0.06629126073623884, -0.19887378220871652,
         -0.15467960838455727, 0.9943689110435718,
         0.9943689110435718, -0.15467960838455727,
        -0.19887378220871652,  0.06629126073623884],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
         0.17677669529663689, -0.53033008588991066,
         0.53033008588991066, -0.17677669529663689, 0.0, 0.0]
    ),
    'rbio2.2': (
        [0.35355339059327379, 0.70710678118654757,
         0.35355339059327379, 0.0, 0.0],
        [0.0, 0.17677669529663689,-0.35355339059327379,
         0.17677669529663689, 0.0]
    ),
    'rbio3.7': (
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
         0.17677669529663689, 0.53033008588991066,
         0.53033008588991066, 0.17677669529663689, 0.0, 0.0],
        [0.06629126073623884,  0.19887378220871652,
        -0.15467960838455727, -0.9943689110435718,
         0.9943689110435718,  -0.15467960838455727,
         0.19887378220871652,  0.06629126073623884,
         0.0, 0.0, 0.0, 0.0]
    ),
}

WAVELET_NAMES = list(FILTERS.keys())


def _dwt1d(signal, lo, hi):
    """1D DWT: convolve + downsample by 2."""
    f = len(lo)
    n = len(signal)
    # Periodic padding
    pad = f - 1
    sig_pad = np.concatenate([signal[-pad:], signal, signal[:pad]])
    lo_arr = np.array(lo)
    hi_arr = np.array(hi)
    cA = np.convolve(sig_pad, lo_arr[::-1], 'valid')[::2][:n // 2]
    cD = np.convolve(sig_pad, hi_arr[::-1], 'valid')[::2][:n // 2]
    return cA, cD


def _idwt1d(cA, cD, lo, hi, out_len):
    """1D inverse DWT: upsample + convolve."""
    n = len(cA)
    lo_r = np.array(lo)[::-1]
    hi_r = np.array(hi)[::-1]
    # Upsample
    up_A = np.zeros(n * 2); up_A[0::2] = cA
    up_D = np.zeros(n * 2); up_D[0::2] = cD
    # Reconstruct
    pad = len(lo) - 1
    rec = (np.convolve(up_A, lo_r, 'full') +
           np.convolve(up_D, hi_r, 'full'))
    # Trim to original length
    start = (len(lo) - 2) // 2 + 1
    rec = rec[start:start + out_len]
    return rec


def apply_iwt(image, wavelet='haar', level=1):
    """
    2D forward DWT.  Returns LL, LH, HL, HH subbands.
    LL = approximation (low-low)
    LH = horizontal details
    HL = vertical details
    HH = diagonal details
    """
    if wavelet not in FILTERS:
        raise ValueError(f"Unknown wavelet '{wavelet}'. Choose from: {WAVELET_NAMES}")
    lo, hi = FILTERS[wavelet]
    img = image.astype(np.float64)
    rows, cols = img.shape

    # Row-wise DWT
    rA = np.zeros((rows, cols // 2))
    rD = np.zeros((rows, cols // 2))
    for i in range(rows):
        rA[i], rD[i] = _dwt1d(img[i], lo, hi)

    # Column-wise DWT on each half
    cA = np.zeros((rows // 2, cols // 2))
    cH = np.zeros((rows // 2, cols // 2))
    cV = np.zeros((rows // 2, cols // 2))
    cD = np.zeros((rows // 2, cols // 2))
    for j in range(cols // 2):
        cA[:, j], cH[:, j] = _dwt1d(rA[:, j], lo, hi)  # LL, LH
        cV[:, j], cD[:, j] = _dwt1d(rD[:, j], lo, hi)  # HL, HH

    return cA, cH, cV, cD, (cA, (cH, cV, cD))


def apply_inverse_iwt(cA, cH, cV, cD, wavelet='haar', original_shape=None):
    """2D inverse DWT. Reconstructs image from subbands."""
    if wavelet not in FILTERS:
        raise ValueError(f"Unknown wavelet '{wavelet}'.")
    lo, hi = FILTERS[wavelet]
    rows2, cols2 = cA.shape
    rows = rows2 * 2
    cols = cols2 * 2

    # Inverse column DWT
    rA = np.zeros((rows, cols2))
    rD = np.zeros((rows, cols2))
    for j in range(cols2):
        rA[:, j] = _idwt1d(cA[:, j], cH[:, j], lo, hi, rows)
        rD[:, j] = _idwt1d(cV[:, j], cD[:, j], lo, hi, rows)

    # Inverse row DWT
    out = np.zeros((rows, cols))
    for i in range(rows):
        out[i] = _idwt1d(rA[i], rD[i], lo, hi, cols)

    if original_shape:
        out = out[:original_shape[0], :original_shape[1]]

    return np.clip(np.round(out), 0, 65535).astype(np.uint16)


def get_capacity(image_shape, wavelet='haar'):
    """Max bits embeddable (3 HF subbands × subband_size)."""
    r, c = image_shape
    return 3 * (r // 2) * (c // 2)
