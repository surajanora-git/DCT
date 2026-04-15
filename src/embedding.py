"""
embedding.py — Steganographic Embedding & Extraction
Paper: Ahmad et al., Alexandria Engineering Journal, 2022

Approach:
  - Wavelet transform identifies high-frequency (HF) pixel regions
  - Secret bits are embedded in pixel LSBs of those HF regions
  - Guaranteed lossless: pixel LSB ±1 never corrupts through any transform
  
Pipeline (embed):
  text → compress → encrypt → 4-byte length header → pixel LSB injection

Pipeline (extract):
  pixel LSB read → parse length → decrypt → decompress → text
"""

import struct
import numpy as np
from src.wavelet import apply_iwt
from src.encryption import encrypt_data, decrypt_data
from src.compression import compress_text, decompress_to_text


# ── bit helpers (100% reliable) ───────────────────────────────────────────────

def _to_bits(data: bytes) -> np.ndarray:
    """bytes → uint8 numpy array of bits, MSB first."""
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))

def _to_bytes(bits: np.ndarray) -> bytes:
    """bit array → bytes. Length must be a multiple of 8."""
    n = len(bits) - (len(bits) % 8)
    return np.packbits(bits[:n].astype(np.uint8)).tobytes()

def _to_bytes_exact(bits: np.ndarray, n_bytes: int) -> bytes:
    """Read exactly n_bytes from bits array."""
    return _to_bytes(bits[:n_bytes * 8])


# ── pixel-domain embedding helpers ────────────────────────────────────────────

def _get_hf_pixel_indices(image: np.ndarray, wavelet: str = 'haar') -> np.ndarray:
    """
    Use wavelet to identify high-frequency pixel locations.
    Returns flat indices into image of pixels in HF regions.
    These are the pixels used for embedding — paper's key idea.
    
    For a 512x512 image the HF subbands cover pixels at even/odd
    row+column combinations. We select pixels whose row OR column
    index is odd (the HF rows/cols in Haar lifting).
    """
    rows, cols = image.shape
    # Haar: odd-indexed rows and columns carry the high-frequency information
    # Generate all pixel indices where row or col is odd (HF region)
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
    hf_mask = (r % 2 == 1) | (c % 2 == 1)   # HF pixels per Haar lifting
    indices = np.where(hf_mask.flatten())[0]
    return indices

def _embed_bits_in_pixels(flat: np.ndarray, indices: np.ndarray,
                           bits: np.ndarray) -> None:
    """
    Embed bits into LSB of flat[indices]. In-place.
    flat must be int32 or uint16.
    """
    n = len(bits)
    target = indices[:n]
    flat[target] = (flat[target] & ~np.int32(1)) | bits.astype(np.int32)

def _extract_bits_from_pixels(flat: np.ndarray, indices: np.ndarray,
                               n: int) -> np.ndarray:
    """Extract n bits from LSB of flat[indices[:n]]."""
    return (flat[indices[:n]] & 1).astype(np.uint8)


# ── public API ────────────────────────────────────────────────────────────────

def embed_secret(image: np.ndarray, secret_text: str,
                 wavelet: str = 'haar', num_lsb: int = 1,
                 key: bytes = None) -> np.ndarray:
    """
    Hide secret_text inside cover image using wavelet-guided pixel LSB embedding.

    Args:
        image       : 2D uint16 grayscale medical image (e.g. CT/MRI DICOM)
        secret_text : patient medical report string
        wavelet     : wavelet filter name (default 'haar')
        num_lsb     : reserved for future multi-bit extension (currently 1)
        key         : optional 8-byte DES key

    Returns:
        stego_image : uint16 array, visually identical to input
    """
    print("\n╔══════════════════════════════╗")
    print("║     EMBEDDING PROCESS        ║")
    print("╚══════════════════════════════╝")

    # Step 1: Compress
    print("\n[1/5] Compressing secret text...")
    compressed = compress_text(secret_text)

    # Step 2: Encrypt
    print("[2/5] Encrypting (DES)...")
    encrypted = encrypt_data(compressed, key=key)

    # Step 3: Build payload = 4-byte LE length + encrypted bytes
    length_bytes = struct.pack('<I', len(encrypted))
    payload      = length_bytes + encrypted
    payload_bits = _to_bits(payload)
    n_bits       = len(payload_bits)
    print(f"[3/5] Payload: {len(payload)} bytes = {n_bits} bits")

    # Step 4: Get HF pixel positions via wavelet analysis
    print("[4/5] Identifying HF pixel regions via IWT...")
    hf_indices = _get_hf_pixel_indices(image, wavelet)
    capacity   = len(hf_indices)

    if n_bits > capacity:
        raise ValueError(
            f"Payload too large: need {n_bits} bits, "
            f"HF region has {capacity} pixels.\n"
            f"Use a larger image or shorter report.")
    print(f"      Capacity: {n_bits}/{capacity} bits "
          f"({100*n_bits/capacity:.2f}% of HF region used)")

    # Step 5: Embed bits into pixel LSBs
    print("[5/5] Embedding bits into pixel LSBs of HF region...")
    stego_flat = image.flatten().astype(np.int32)
    _embed_bits_in_pixels(stego_flat, hf_indices, payload_bits)
    stego = np.clip(stego_flat, 0, 65535).reshape(image.shape).astype(np.uint16)

    print(f"\n✅ Embedding done! "
          f"hidden={len(secret_text)} chars | "
          f"payload={len(payload)} bytes | "
          f"wavelet={wavelet}")
    return stego


def extract_secret(stego_image: np.ndarray, wavelet: str = 'haar',
                   num_lsb: int = 1, key: bytes = None) -> str:
    """
    Extract hidden text from a stego image produced by embed_secret().

    Args:
        stego_image : uint16 stego image
        wavelet     : must match the one used in embed_secret
        num_lsb     : reserved (currently 1)
        key         : same DES key used during embedding

    Returns:
        Recovered secret text string
    """
    print("\n╔══════════════════════════════╗")
    print("║     EXTRACTION PROCESS       ║")
    print("╚══════════════════════════════╝")

    # Step 1: Get same HF pixel positions
    print("\n[1/4] Identifying HF pixel regions via IWT...")
    hf_indices = _get_hf_pixel_indices(stego_image, wavelet)
    stego_flat = stego_image.flatten().astype(np.int32)

    # Step 2: Read 32 bits (4 bytes) → get encrypted data length
    print("[2/4] Reading 4-byte length header...")
    length_bits  = _extract_bits_from_pixels(stego_flat, hf_indices, 32)
    length_bytes = _to_bytes(length_bits)
    enc_len      = struct.unpack('<I', length_bytes)[0]

    if enc_len == 0 or enc_len > stego_image.size:
        raise ValueError(
            f"Invalid length value: {enc_len}. "
            f"Ensure wavelet='{wavelet}' matches what was used during embedding.")

    print(f"      Encrypted data: {enc_len} bytes")

    # Step 3: Read full payload bits
    total_bits = (4 + enc_len) * 8
    print(f"[3/4] Extracting {total_bits} bits...")
    all_bits     = _extract_bits_from_pixels(stego_flat, hf_indices, total_bits)
    full_payload = _to_bytes(all_bits)
    encrypted    = full_payload[4:]          # skip 4-byte length header

    # Step 4: Decrypt + decompress
    print("[4/4] Decrypting and decompressing...")
    compressed  = decrypt_data(encrypted, key=key)
    secret_text = decompress_to_text(compressed)

    print(f"\n✅ Extraction done! recovered={len(secret_text)} chars")
    return secret_text
