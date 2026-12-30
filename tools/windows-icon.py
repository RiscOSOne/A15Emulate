# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
"""Wrap the existing A15Emulate ICNS PNG payloads unchanged in a Windows ICO."""
from pathlib import Path
import struct
import sys

data = Path(sys.argv[1]).read_bytes()
if data[:4] != b'icns':
    raise ValueError("Expected an ICNS file")
images = {}
pos = 8
while pos < len(data):
    size, = struct.unpack_from('>I', data, pos + 4)
    if size < 8 or pos + size > len(data):
        raise ValueError("Invalid ICNS chunk size")
    png = data[pos + 8:pos + size]
    pos += size
    if png[:8] != b'\x89PNG\r\n\x1a\n':
        continue
    width, height = struct.unpack_from('>II', png, 16)
    if width == height and 16 <= width <= 256:
        images[width] = png
if not {32, 256}.issubset(images):
    raise ValueError("Missing application icon sizes")
header = bytearray(struct.pack('<HHH', 0, 1, len(images)))
body = bytearray()
for width, png in sorted(images.items()):
    header += struct.pack('<BBBBHHII', width % 256, width % 256, 0, 0, 1, 32,
                          len(png), 6 + 16 * len(images) + len(body))
    body += png
Path(sys.argv[2]).write_bytes(header + body)
