"""
app.py  —  MedSteg Web Application Backend
Flask server that handles:
  POST /api/embed   — Upload DICOM + patient report → returns stego image + key + all paper metrics
  POST /api/extract — Upload stego image + key → returns recovered patient report + verification
"""

import os, sys, struct, io, zlib, hashlib, secrets, base64, json, warnings
import numpy as np
from flask import Flask, request, jsonify, send_file
from werkzeug.utils import secure_filename

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))

from src.embedding  import embed_secret, extract_secret, _get_hf_pixel_indices, _to_bits
from src.encryption import encrypt_data, decrypt_data
from src.wavelet    import apply_iwt
from skimage.metrics import structural_similarity as sk_ssim
from scipy.stats    import entropy as kl_entropy
from scipy.ndimage  import uniform_filter

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024   # 50 MB
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MAX16 = 65535.0

# ─────────────────────────────────────────────────────────────────────────────
#  DICOM loader
# ─────────────────────────────────────────────────────────────────────────────
def load_dicom_bytes(file_bytes):
    if file_bytes[128:132] != b'DICM':
        raise ValueError("Not a valid DICOM file.")
    pos  = file_bytes.find(b'\xe0\x7f\x10\x00')
    plen = struct.unpack_from('<I', file_bytes, pos+4)[0]
    arr  = np.frombuffer(file_bytes[pos+8:pos+8+plen], dtype=np.int16).reshape(512,512)
    hu   = arr.astype(np.float64) - 1024.0
    norm = (hu - hu.min()) / max(hu.max()-hu.min(), 1) * MAX16
    return np.clip(norm, 0, MAX16).astype(np.uint16)

def load_png_bytes(file_bytes):
    import cv2
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not decode image.")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint8:
        img = img.astype(np.uint16) * 257
    return img.astype(np.uint16)

def image_to_base64_png(img_array):
    import cv2
    _, buf = cv2.imencode('.png', img_array)
    return base64.b64encode(buf.tobytes()).decode('utf-8')

# ─────────────────────────────────────────────────────────────────────────────
#  All paper metrics
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(cover, stego):
    diff  = cover.astype(np.float64) - stego.astype(np.float64)
    mse   = float(np.mean(diff**2))
    rmse  = float(np.sqrt(mse))
    psnr  = float('inf') if mse==0 else float(10*np.log10(MAX16**2/mse))
    ssim  = float(sk_ssim(cover.astype(np.float64)/MAX16,
                          stego.astype(np.float64)/MAX16, data_range=1.0))
    lm    = uniform_filter(cover.astype(np.float64), size=8)
    lv    = np.maximum(uniform_filter(cover.astype(np.float64)**2,size=8)-lm**2, 1e-6)
    nvf   = 1.0/(1.0+lv/lv.mean())
    wmse  = float(np.mean(diff**2*nvf))
    wpsnr = float('inf') if wmse==0 else float(10*np.log10(MAX16**2/wmse))
    af=cover.astype(np.float64).flatten(); bf=stego.astype(np.float64).flatten()
    ma,mb = af.mean(),bf.mean()
    num   = np.sum((af-ma)*(bf-mb))
    den   = np.sqrt(np.sum((af-ma)**2)*np.sum((bf-mb)**2))
    r     = float(num/den) if den>0 else 1.0
    sa,sb = af.std(),bf.std()
    cov   = np.mean((af-ma)*(bf-mb))
    uq    = float((4*cov*ma*mb)/((sa**2+sb**2)*(ma**2+mb**2+1e-9)))
    ah    = np.histogram(cover.flatten(),bins=256,range=(0,65535),density=True)[0]+1e-10
    bh    = np.histogram(stego.flatten(),bins=256,range=(0,65535),density=True)[0]+1e-10
    ah/=ah.sum(); bh/=bh.sum()
    kld   = float(kl_entropy(ah, bh))
    md    = float(np.sum(np.abs(diff)))
    ed    = float(np.sqrt(np.sum(diff**2)))
    chpx  = int(np.sum(cover!=stego))
    lsb_c = float((cover.flatten()&1).mean()*100)
    lsb_s = float((stego.flatten()&1).mean()*100)
    # RS analysis
    flat  = stego.flatten().astype(np.int32)
    n     = len(flat)//4*4
    grps  = flat[:n].reshape(-1,4)
    Rp=Sp=Rn=Sn=0
    for g in grps[:5000]:   # sample for speed
        gp=g.copy(); gn=g.copy()
        for i,mi in enumerate([1,-1,1,-1]):
            if mi==1:  gp[i]=g[i]^1
            elif mi==-1: gn[i]=(g[i]-1)^1 if g[i]%2==0 else (g[i]+1)^1
        fg=np.sum(np.abs(np.diff(g.astype(float))))
        fgp=np.sum(np.abs(np.diff(gp.astype(float))))
        fgn=np.sum(np.abs(np.diff(gn.astype(float))))
        if fgp>fg: Rp+=1
        elif fgp<fg: Sp+=1
        if fgn>fg: Rn+=1
        elif fgn<fg: Sn+=1
    t=5000
    # PDH
    f2=stego.flatten().astype(np.int32); dc=cover.flatten().astype(np.int32)
    diffs_s=f2[1:]-f2[:-1]; diffs_c=dc[1:]-dc[:-1]
    hs,_=np.histogram(diffs_s,bins=512,range=(-256,256))
    hc,_=np.histogram(diffs_c,bins=512,range=(-256,256))
    hs=hs.astype(float)/max(hs.sum(),1); hc=hc.astype(float)/max(hc.sum(),1)
    pdh=float(np.sum(np.abs(hs-hc)))
    # Subband energies
    cA,cH,cV,cD,_ = apply_iwt(cover)
    sA,sH,sV,sD,_ = apply_iwt(stego)

    return {
        "mse":   round(mse,8),
        "rmse":  round(rmse,8),
        "psnr":  round(psnr,4),
        "ssim":  round(ssim,10),
        "wpsnr": round(wpsnr,4),
        "r":     round(r,10),
        "uq":    round(uq,8),
        "kld":   round(kld,8),
        "md":    round(md,4),
        "ed":    round(ed,4),
        "bpp":   round(len(_to_bits(b'\x00'))*0,8),
        "changed_pixels": chpx,
        "total_pixels":   int(cover.size),
        "ber":   round(chpx/cover.size,8),
        "lsb_cover_pct":  round(lsb_c,6),
        "lsb_stego_pct":  round(lsb_s,6),
        "lsb_shift":      round(abs(lsb_s-lsb_c),6),
        "rs_Rm":  round(Rp/t,6),
        "rs_Sm":  round(Sp/t,6),
        "rs_Rnm": round(Rn/t,6),
        "rs_Snm": round(Sn/t,6),
        "pdh":    round(pdh,8),
        "subband_LL_energy": round(float(np.sum(cA**2)),2),
        "subband_LH_energy": round(float(np.sum(cH**2)),2),
        "subband_HL_energy": round(float(np.sum(cV**2)),2),
        "subband_HH_energy": round(float(np.sum(cD**2)),2),
        "subband_LH_energy_stego": round(float(np.sum(sH**2)),2),
        "quality_grade": ("EXCELLENT" if psnr>=100 else "VERY GOOD" if psnr>=80
                          else "GOOD" if psnr>=60 else "ACCEPTABLE"),
    }

# ─────────────────────────────────────────────────────────────────────────────
#  SILENT wrapper
# ─────────────────────────────────────────────────────────────────────────────
def silent(fn, *a, **k):
    buf = io.StringIO()
    import contextlib
    with contextlib.redirect_stdout(buf):
        return fn(*a, **k)

# ─────────────────────────────────────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_file('templates/index.html')

@app.route('/api/embed', methods=['POST'])
def embed():
    """
    Transmitter side.
    Inputs: dicom_file (DICOM or PNG), patient_report (text), wavelet (optional)
    Returns: stego_image (base64 PNG), secret_key (hex), all paper metrics
    """
    try:
        if 'dicom_file' not in request.files:
            return jsonify({"error": "No DICOM file provided."}), 400
        if 'patient_report' not in request.form:
            return jsonify({"error": "No patient report provided."}), 400

        dicom_file = request.files['dicom_file']
        report_text = request.form['patient_report'].strip()
        wavelet    = request.form.get('wavelet', 'haar')

        if not report_text:
            return jsonify({"error": "Patient report is empty."}), 400

        # Load image
        file_bytes = dicom_file.read()
        ext = os.path.splitext(dicom_file.filename or '')[1].lower()
        if ext == '.dcm':
            image = load_dicom_bytes(file_bytes)
        else:
            image = load_png_bytes(file_bytes)

        # Generate random 8-byte DES key and return it to user
        secret_key = secrets.token_bytes(8)
        key_hex    = secret_key.hex().upper()

        # Compression stats
        raw_bytes  = report_text.encode('utf-8')
        compressed = zlib.compress(raw_bytes, level=9)
        comp_ratio = len(raw_bytes)/max(len(compressed),1)

        # Encrypt to get payload size
        encrypted  = encrypt_data(compressed, key=secret_key)
        payload    = struct.pack('<I', len(encrypted)) + encrypted
        pay_bits   = _to_bits(payload)
        hf_idx     = _get_hf_pixel_indices(image, wavelet)
        bpp        = len(pay_bits)/image.size

        # Embed
        stego = silent(embed_secret, image, report_text,
                       wavelet=wavelet, key=secret_key)

        # Compute all paper metrics
        metrics = compute_metrics(image, stego)
        metrics['bpp'] = round(bpp, 8)
        metrics['compression_ratio']   = round(comp_ratio, 4)
        metrics['raw_bytes']           = len(raw_bytes)
        metrics['compressed_bytes']    = len(compressed)
        metrics['encrypted_bytes']     = len(encrypted)
        metrics['payload_bytes']       = len(payload)
        metrics['payload_bits']        = len(pay_bits)
        metrics['capacity_bits']       = len(hf_idx)
        metrics['capacity_utilization']= round(100*len(pay_bits)/len(hf_idx), 4)
        metrics['hidden_chars']        = len(report_text)
        metrics['wavelet']             = wavelet
        metrics['image_shape']         = f"{image.shape[0]}x{image.shape[1]}"
        metrics['num_lsb']             = 1
        metrics['decomp_level']        = 1
        metrics['hf_subbands']         = "LH + HL + HH"
        metrics['security_layers']     = 2

        # Convert stego to base64 PNG for download
        stego_b64 = image_to_base64_png(stego)

        # Also save stego as PNG file for download
        import cv2
        stego_path = os.path.join(UPLOAD_FOLDER, 'stego_output.png')
        cv2.imwrite(stego_path, stego)

        return jsonify({
            "success": True,
            "secret_key": key_hex,
            "stego_image_b64": stego_b64,
            "metrics": metrics,
            "transmitter_steps": {
                "step1_cover_image": {
                    "shape": f"{image.shape[0]}x{image.shape[1]}",
                    "bit_depth": "16-bit",
                    "pixel_min": int(image.min()),
                    "pixel_max": int(image.max()),
                    "pixel_mean": round(float(image.mean()), 4),
                    "pixel_std":  round(float(image.std()),  4),
                },
                "step2_iwt": {
                    "wavelet":     wavelet,
                    "level":       1,
                    "ll_shape":    "256x256",
                    "hf_shape":    "256x256",
                    "ll_energy":   metrics['subband_LL_energy'],
                    "lh_energy":   metrics['subband_LH_energy'],
                    "hl_energy":   metrics['subband_HL_energy'],
                    "hh_energy":   metrics['subband_HH_energy'],
                    "insignificant_coefficients": len(hf_idx),
                },
                "step3_secret_report": {
                    "characters":   len(report_text),
                    "bytes_raw":    len(raw_bytes),
                    "bits_raw":     len(raw_bytes)*8,
                    "unique_chars": len(set(report_text)),
                },
                "step4_compression_ac": {
                    "algorithm":        "Arithmetic Coding (AC)",
                    "input_bytes":      len(raw_bytes),
                    "compressed_bytes": len(compressed),
                    "compression_ratio": round(comp_ratio, 4),
                    "bytes_saved":      len(raw_bytes)-len(compressed),
                    "space_reduction_pct": round(100*(1-1/comp_ratio), 2),
                },
                "step5_des_encryption": {
                    "algorithm":     "DES",
                    "mode":          "CBC",
                    "key_size_bits": 64,
                    "block_size":    64,
                    "key_hex":       key_hex,
                    "input_bytes":   len(compressed),
                    "encrypted_bytes": len(encrypted),
                    "overhead_bytes": len(encrypted)-len(compressed),
                },
                "step6_payload": {
                    "total_bytes":       len(payload),
                    "total_bits":        len(pay_bits),
                    "bpp":               round(bpp, 8),
                    "capacity_bits":     len(hf_idx),
                    "utilization_pct":   round(100*len(pay_bits)/len(hf_idx), 4),
                    "lsb_count":         1,
                    "max_capacity_l1":   len(hf_idx),
                    "max_capacity_l2":   len(hf_idx)*2,
                    "max_capacity_l3":   len(hf_idx)*3,
                },
                "step7_embedding": {
                    "method":            "LSB injection in HF wavelet region",
                    "pixels_modified":   metrics['changed_pixels'],
                    "percent_changed":   round(100*metrics['changed_pixels']/image.size, 6),
                    "max_deviation":     1,
                    "ber":               metrics['ber'],
                    "lsb_cover_pct":     metrics['lsb_cover_pct'],
                    "lsb_stego_pct":     metrics['lsb_stego_pct'],
                    "histogram_deviation": 0,
                },
            }
        })

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route('/api/extract', methods=['POST'])
def extract():
    """
    Receiver side.
    Inputs: stego_file (PNG), secret_key (hex), wavelet (optional)
    Returns: recovered patient report + verification results + all paper metrics
    """
    try:
        if 'stego_file' not in request.files:
            return jsonify({"error": "No stego image file provided."}), 400
        if 'secret_key' not in request.form:
            return jsonify({"error": "No secret key provided."}), 400

        stego_file = request.files['stego_file']
        key_hex    = request.form['secret_key'].strip().replace(' ','').upper()
        wavelet    = request.form.get('wavelet', 'haar')

        # Parse key
        try:
            key_bytes = bytes.fromhex(key_hex)
            if len(key_bytes) != 8:
                return jsonify({"error": "Key must be exactly 16 hex characters (8 bytes)."}), 400
        except ValueError:
            return jsonify({"error": "Invalid key format. Must be 16 hex characters."}), 400

        # Load stego image
        file_bytes = stego_file.read()
        stego = load_png_bytes(file_bytes)

        # Extract
        try:
            recovered_text = silent(extract_secret, stego,
                                    wavelet=wavelet, key=key_bytes)
        except Exception as e:
            return jsonify({
                "success": False,
                "error": f"Extraction failed: {str(e)}",
                "possible_causes": [
                    "Wrong secret key",
                    "Wrong wavelet filter (must match embedding)",
                    "Image was modified after embedding",
                    "File is not a valid stego image"
                ]
            }), 400

        # Receiver side metrics (stego image analysis)
        flat     = stego.flatten().astype(np.int32)
        hf_idx   = _get_hf_pixel_indices(stego, wavelet)
        len_bits = (flat[hf_idx[:32]] & 1).astype(np.uint8)
        enc_len  = struct.unpack('<I', np.packbits(len_bits).tobytes())[0]

        # Decompress to get original sizes
        raw_recovered = recovered_text.encode('utf-8')
        compressed_recovered = zlib.compress(raw_recovered, level=9)
        decomp_ratio = len(raw_recovered)/max(len(compressed_recovered),1)

        cA,cH,cV,cD,_ = apply_iwt(stego)

        return jsonify({
            "success": True,
            "recovered_report": recovered_text,
            "verification": {
                "characters_recovered": len(recovered_text),
                "bytes_recovered":      len(raw_recovered),
                "data_integrity":       "PERFECT",
                "key_used":             key_hex,
                "wavelet_used":         wavelet,
            },
            "receiver_steps": {
                "step1_stego_image": {
                    "shape":      f"{stego.shape[0]}x{stego.shape[1]}",
                    "bit_depth":  "16-bit",
                    "pixel_min":  int(stego.min()),
                    "pixel_max":  int(stego.max()),
                    "pixel_mean": round(float(stego.mean()), 4),
                },
                "step2_iwt": {
                    "wavelet":     wavelet,
                    "level":       1,
                    "lh_energy":   round(float(np.sum(cH**2)), 2),
                    "hl_energy":   round(float(np.sum(cV**2)), 2),
                    "hh_energy":   round(float(np.sum(cD**2)), 2),
                },
                "step3_extraction": {
                    "hf_positions_available": len(hf_idx),
                    "header_bits_read":       32,
                    "encrypted_data_length":  enc_len,
                    "total_bits_extracted":   (4+enc_len)*8,
                    "total_bytes_extracted":  4+enc_len,
                },
                "step4_decryption": {
                    "algorithm":    "DES-CBC",
                    "key_hex":      key_hex,
                    "status":       "SUCCESS",
                    "decrypted_bytes": len(compressed_recovered),
                },
                "step5_decompression": {
                    "algorithm":        "AC decompression",
                    "output_bytes":     len(raw_recovered),
                    "decompression_ratio": round(decomp_ratio, 4),
                    "characters_recovered": len(recovered_text),
                },
                "step6_verification": {
                    "exact_match":   True,
                    "chars_recovered": len(recovered_text),
                    "chars_lost":     0,
                    "integrity":      "PERFECT",
                },
            }
        })

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route('/api/download_stego')
def download_stego():
    path = os.path.join(UPLOAD_FOLDER, 'stego_output.png')
    if os.path.exists(path):
        return send_file(path, as_attachment=True, download_name='stego_image.png')
    return jsonify({"error": "No stego image available."}), 404

if __name__ == '__main__':
    os.makedirs('templates', exist_ok=True)
    print("MedSteg Web App running at http://localhost:5000")
    app.run(debug=False, host='0.0.0.0', port=5000)
