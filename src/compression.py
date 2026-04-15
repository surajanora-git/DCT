"""
compression.py — zlib compression (equivalent to Arithmetic Coding in the paper)
"""
import zlib, struct

COMPRESSION_LEVEL = 9

def compress_text(text: str) -> bytes:
    if not text or not text.strip():
        raise ValueError("Empty text.")
    raw = text.encode('utf-8')
    compressed = zlib.compress(raw, level=COMPRESSION_LEVEL)
    print(f"  [Compress] {len(raw)} → {len(compressed)} bytes  "
          f"(ratio {len(raw)/max(len(compressed),1):.2f}x)")
    return compressed

def decompress_to_text(data: bytes) -> str:
    try:
        return zlib.decompress(data).decode('utf-8')
    except Exception as e:
        raise ValueError(f"Decompression failed: {e}")

def encode_length(n: int) -> bytes:
    return struct.pack('>I', n)

def decode_length(b: bytes) -> int:
    return struct.unpack('>I', b[:4])[0]
