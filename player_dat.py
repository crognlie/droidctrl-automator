from __future__ import annotations

import gzip
import hmac
import hashlib

from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

MAGIC = b'TDS1'
GZIP_MAGIC = b'\x1f\x8b'
FORMAT_VERSION = 1
IV_LEN = 16
MAC_LEN = 32
HEADER_LEN = 4 + 1 + IV_LEN + MAC_LEN  # 53

_MASK_KEY = bytes.fromhex(
    '35579b228db61a72ec95c09780202a9bfacb0c740c052bd4e83be882f3d8ec5d'
)


def _u32(n: int) -> int:
    return n & 0xFFFFFFFF


def _ror32(n: int, bits: int) -> int:
    n &= 0xFFFFFFFF
    return ((n >> bits) | (n << (32 - bits))) & 0xFFFFFFFF


def fill_primary(n: int) -> bytes:
    out = bytearray(n)
    acc = 0
    state = 7
    mixed = 0x9E3779B1
    for i in range(n):
        mixed = _u32(state ^ mixed)
        state = _u32(state + 0x83)
        mixed = _u32(mixed * 0x9E3779B1)
        mixed = _u32(mixed ^ (mixed >> 15))
        out[i] = (acc + mixed) & 0xFF
        acc = _u32(acc + 0x1D)
    return bytes(out)


def fill_secondary(n: int) -> bytes:
    out = bytearray(n)
    acc = 0
    state = 0x27D4EB2F
    inc = 0xB
    for i in range(n):
        state = _u32(inc ^ _ror32(state, 25))
        inc = _u32(inc + 0x61)
        state = _u32(state * 0x9E37)
        out[i] = (acc ^ (state >> 11)) & 0xFF
        acc = _u32(acc + 0x35)
    return bytes(out)


def _ror8(n: int, bits: int) -> int:
    n &= 0xFF
    bits &= 7
    return ((n >> bits) | (n << (8 - bits))) & 0xFF


def _fnv1a(buf: bytes) -> int:
    h = 0x811C9DC5
    for b in buf:
        h = _u32((h ^ b) * 0x01000193)
    return h


def unmask(data: bytes, key: bytes = _MASK_KEY) -> bytes:
    """Inverse of MaskBytes(..., forward=false)."""
    h = _fnv1a(key)
    idx = 3
    out = bytearray(data)
    for i, b in enumerate(data):
        h = _u32(h * 0x0019660D + key[i & 31])
        h = _u32(h + 0x3C6EF35F)
        mix = ((h >> 24) ^ (h >> 9)) & 0xFF
        k = key[idx & 31] ^ mix
        rot = (h >> 6) & 7
        add = (h >> 13) & 0xFF
        out[i] = ((_ror8(b, rot) - add) & 0xFF) ^ k
        idx += 5
    return bytes(out)


def _decode_tds1(raw: bytes) -> bytes:
    if len(raw) < HEADER_LEN or (len(raw) - HEADER_LEN) % 16:
        raise ValueError('encrypted save is truncated')
    version = raw[4]
    if version != FORMAT_VERSION:
        raise ValueError(f'unsupported encrypted save version {version}')
    iv = raw[5:21]
    mac = raw[21:53]
    body = raw[53:]
    key = fill_secondary(32)
    digest = hmac.new(key, bytes([version]) + iv + body, hashlib.sha256).digest()
    if not hmac.compare_digest(digest, mac):
        raise ValueError('encrypted save MAC mismatch')
    decryptor = Cipher(algorithms.AES(fill_primary(32)), modes.CBC(iv)).decryptor()
    plain = decryptor.update(body) + decryptor.finalize()
    unpadder = padding.PKCS7(128).unpadder()
    try:
        plain = unpadder.update(plain) + unpadder.finalize()
    except ValueError as exc:
        raise ValueError('encrypted save padding is invalid') from exc
    return unmask(plain)


def decrypt_player_dat(raw: bytes) -> bytes:
    """Return the gzipped save with any TDS1 encryption removed.

    Handles a TDS1 save (decrypts to gzip), a TDS1 save wrapped in an outer
    gzip, a plain gzip save (returned as is), and a raw NRBF save (gzipped
    so the result is always gzip).
    """
    if raw[:2] == GZIP_MAGIC:
        inner = gzip.decompress(raw)
        if inner[:4] != MAGIC:
            return raw
        raw = inner
    if raw[:4] == MAGIC:
        raw = _decode_tds1(raw)
    if raw[:2] != GZIP_MAGIC:
        raw = gzip.compress(raw)
    return raw


def decode_player_dat(raw: bytes) -> bytes:
    """Return NRBF bytes from a gzip save, a raw NRBF save, or a TDS1 save."""
    return gzip.decompress(decrypt_player_dat(raw))
