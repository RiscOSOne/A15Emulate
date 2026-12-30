#!/bin/bash
# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
set -euo pipefail
cd "$(dirname "$0")/.."
app=dist/A15Emulate.app
resources="$app/Contents/Resources"
out="${A15_RELEASE_DIR:-$PWD/build/release}"
mkdir -p "$out"
codesign --verify --deep --strict "$app"
rom=RomSet/RO5-Titanium-5.31-CoreV5-4G.rom
cmp "$resources/riscos.rom" "$rom"
cmp "$resources/coreV7-default-cmos.bin" RomSet/coreV7-default-cmos.bin
cp "$rom" "$out/"
ditto -c -k --keepParent --norsrc --noextattr "$app" "$out/A15Emulate-macOS-arm64.zip"
python3 -B - "$resources/HostFS-Default" "$out" <<'PY'
from pathlib import Path
import sys,zipfile
from tools.disc_contents import excluded,filtered,iris_one
base,out=map(Path,sys.argv[1:])
allow_one=iris_one(base/'Apps/!Iris')
with zipfile.ZipFile(out/'A15Emulate-Basic-Disc.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(base.rglob('*')):
        if f.is_symlink() or f.name.startswith('._') or f.name=='.DS_Store':
            raise RuntimeError(f)
        z.write(f,'HostFS/'+f.relative_to(base).as_posix())
with zipfile.ZipFile(out/'A15Emulate-Basic-Disc.zip') as z, zipfile.ZipFile(out/'A15Emulate-macOS-arm64.zip') as a:
    assert not z.testzip() and not a.testzip()
    prefix='A15Emulate.app/Contents/Resources/HostFS-Default/'
    assert {n[7:] for n in z.namelist() if not n.endswith('/')} == {
        n[len(prefix):] for n in a.namelist() if n.startswith(prefix) and not n.endswith('/')}
    for n in z.namelist():
        if excluded(n,allow_one) or (not n.endswith('/') and filtered(n,z.read(n)) != z.read(n)):
            raise RuntimeError('Unexpected browser or shortcut: '+n)
        if not n.endswith('/'):
            assert z.read(n)==a.read('A15Emulate.app/Contents/Resources/HostFS-Default/'+n[7:])
    print(len(z.namelist()),'disc entries checked')
PY
cd "$out"
shasum -a 256 A15Emulate-{Basic-Disc,macOS-arm64}.zip RO5-Titanium-5.31-CoreV5-4G.rom > SHA256SUMS
shasum -a 256 -c SHA256SUMS
