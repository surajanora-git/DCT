"""metrics.py — MSE, RMSE, PSNR, SSIM"""
import numpy as np
from skimage.metrics import structural_similarity as _ssim

def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64))**2))

def rmse(a, b):
    return float(np.sqrt(mse(a, b)))

def psnr(a, b, max_val=None):
    if max_val is None:
        max_val = 65535.0 if a.dtype == np.uint16 else 255.0
    e = mse(a, b)
    return float('inf') if e == 0 else float(10 * np.log10(max_val**2 / e))

def ssim(a, b):
    mv = 65535.0 if a.dtype == np.uint16 else 255.0
    return float(_ssim(a.astype(np.float64)/mv, b.astype(np.float64)/mv, data_range=1.0))

def all_metrics(a, b):
    return {'MSE': mse(a,b), 'RMSE': rmse(a,b), 'PSNR': psnr(a,b), 'SSIM': ssim(a,b)}

def print_metrics(a, b, label=''):
    m = all_metrics(a, b)
    hdr = f"QUALITY METRICS{' — ' + label if label else ''}"
    print(f"\n{'─'*len(hdr)}")
    print(hdr)
    print(f"{'─'*len(hdr)}")
    print(f"  MSE   (↓) : {m['MSE']:.6f}")
    print(f"  RMSE  (↓) : {m['RMSE']:.6f}")
    print(f"  PSNR  (↑) : {m['PSNR']:.4f} dB")
    print(f"  SSIM  (↑) : {m['SSIM']:.6f}")
    p = m['PSNR']
    grade = ("PERFECT" if p==float('inf') else
             "EXCELLENT ★★★★★" if p>=65 else
             "VERY GOOD ★★★★☆" if p>=58 else
             "GOOD ★★★☆☆"      if p>=50 else
             "ACCEPTABLE ★★☆☆☆" if p>=40 else "POOR ★☆☆☆☆")
    print(f"\n  Grade : {grade}")
    return m

def compare_wavelets(original, stego_dict):
    results = {}
    print(f"\n{'Wavelet':<14} {'MSE':>10} {'RMSE':>10} {'PSNR':>10} {'SSIM':>10}")
    print("─"*56)
    for name, stego in stego_dict.items():
        m = all_metrics(original, stego)
        results[name] = m
        print(f"{name:<14} {m['MSE']:>10.6f} {m['RMSE']:>10.6f} "
              f"{m['PSNR']:>10.4f} {m['SSIM']:>10.6f}")
    best = max(results, key=lambda k: results[k]['PSNR'])
    print(f"\n  Best PSNR: {best} ({results[best]['PSNR']:.4f} dB)")
    return results
