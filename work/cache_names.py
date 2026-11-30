"""Reversible cache names derived from intervention tags, without file digests."""
import base64
import os
from pathlib import Path
import zlib


def cache_key(tag):
    # Base32 is unambiguous on Windows' case-insensitive filesystem. Raw DEFLATE
    # reduces repeated quota vectors without adding a checksum or truncating IDs.
    compressor = zlib.compressobj(wbits=-15)
    data = compressor.compress(tag.encode('utf8')) + compressor.flush()
    return 'k' + base64.b32encode(data).decode('ascii').rstrip('=')


def cache_path(folder, tag, prefix='loss', create=True):
    key = cache_key(tag)
    parts = [key[i:i + 100] for i in range(0, len(key), 100)]
    path = Path(folder) / 'named_cache_v1' / prefix
    path = path.joinpath(*parts[:-1], parts[-1] + '.npy')
    if os.name == 'nt':
        # Full quota vectors can exceed Windows' default 260-character limit.
        absolute = str(path.resolve())
        if not absolute.startswith('\\\\?\\'):
            absolute = '\\\\?\\UNC\\' + absolute[2:] if absolute.startswith('\\\\') else '\\\\?\\' + absolute
        path = Path(absolute)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path
