"""
encryption.py — DES encryption using pycryptodome (preferred) with
fallback to the built-in cryptography library.
"""
import os, hashlib

# ── Try pycryptodome first (faster, simpler) ──────────────────────────────────
try:
    from Crypto.Cipher import DES
    from Crypto.Util.Padding import pad, unpad
    _BACKEND = 'pycryptodome'
except ImportError:
    _BACKEND = 'cryptography'

_DEFAULT_KEY = b'MedSteg!'   # exactly 8 bytes

def _key(k):
    k = k or _DEFAULT_KEY
    if len(k) != 8:
        raise ValueError("DES key must be exactly 8 bytes.")
    return k

def encrypt_data(data: bytes, key: bytes = None) -> bytes:
    k  = _key(key)
    iv = os.urandom(8)
    if _BACKEND == 'pycryptodome':
        cipher = DES.new(k, DES.MODE_CBC, iv)
        return iv + cipher.encrypt(pad(data, 8))
    else:
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        from cryptography.hazmat.backends import default_backend
        from cryptography.hazmat.primitives import padding as _p
        # Pad manually
        padder  = _p.PKCS7(64).padder()
        padded  = padder.update(data) + padder.finalize()
        # Use AES-128 as a stand-in only if TripleDES is unavailable
        try:
            from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
        except ImportError:
            from cryptography.hazmat.primitives.ciphers.algorithms import TripleDES
        cipher  = Cipher(TripleDES(k * 3), modes.CBC(iv), backend=default_backend())
        enc     = cipher.encryptor()
        return iv + enc.update(padded) + enc.finalize()

def decrypt_data(data: bytes, key: bytes = None) -> bytes:
    k          = _key(key)
    iv         = data[:8]
    ciphertext = data[8:]
    if _BACKEND == 'pycryptodome':
        cipher = DES.new(k, DES.MODE_CBC, iv)
        return unpad(cipher.decrypt(ciphertext), 8)
    else:
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        from cryptography.hazmat.backends import default_backend
        from cryptography.hazmat.primitives import padding as _p
        try:
            from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
        except ImportError:
            from cryptography.hazmat.primitives.ciphers.algorithms import TripleDES
        cipher   = Cipher(TripleDES(k * 3), modes.CBC(iv), backend=default_backend())
        dec      = cipher.decryptor()
        padded   = dec.update(ciphertext) + dec.finalize()
        unpadder = _p.PKCS7(64).unpadder()
        return unpadder.update(padded) + unpadder.finalize()

def compute_checksum(data: bytes) -> bytes:
    return hashlib.md5(data).digest()

def verify_checksum(data: bytes, checksum: bytes) -> bool:
    return hashlib.md5(data).digest() == checksum
