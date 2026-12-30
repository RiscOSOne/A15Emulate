#!/usr/bin/env python3
# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
"""Package the selected Shield sprite records for RISC OS IconSprites lookup."""
import struct
import sys
from pathlib import Path

def records(path):
    data = path.read_bytes()
    count, offset, end = struct.unpack_from('<3I', data)
    offset -= 4
    for _ in range(count):
        size, name = struct.unpack_from('<I12s', data, offset)
        if size < 44 or offset + size > len(data):
            raise ValueError(path)
        yield name.split(b'\0')[0].lower(), data[offset:offset+size]
        offset += size
    if offset != end-4:
        raise ValueError(path)

def stage(root):
    shield = root / '!Boot/Resources/!ThemeDefs/Themes/Shield'
    for suffix in ('', '11', '22'):
        source = dict(records(shield / ('Sprites'+suffix+',ff9')))
        for stem in ('!Sprites', 'CoSprite', '5Sprites'):
            for path in list(root.rglob(stem+suffix+',ff9')):
                if set(path.parts) & {'Shield','Ursula','Morris4','Pinboard32Backup'}:
                    continue
                original = list(records(path))
                if not any(k in source for k, _ in original):
                    continue
                body = b''.join(source.get(k, v) for k, v in original)
                target = path.parent/'Shield'/path.name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(struct.pack('<3I',len(original),16,len(body)+16)+body)
                assert len(list(records(target))) == len(original)
    assert dict(records(root/'!Boot/Themes/Shield/!Sprites22,ff9'))[b'!boot'] == dict(records(shield/'Sprites22,ff9'))[b'!boot']

if __name__ == '__main__':
    stage(Path(sys.argv[1]))
