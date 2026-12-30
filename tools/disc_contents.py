# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
"""Shared policy for generated HostFS defaults and portable disc archives."""
from pathlib import Path
import hashlib
import os
import re
import shutil
import sys

APP = re.compile(r'!iris(?:ram|[ _-]?2(?:\.\d+)?)?', re.I)
PIN = re.compile(rb'^\s*(?:X\s+)?Pin\s+[^\r\n]*[.:/]!iris(?:ram|[ _-]?2(?:\.\d+)?)?"?(?=\s|$)', re.I)


IRIS1_SHA = '4f0d066722c5d3c1cff313e0e3fbe44c857949ee4cc3c2388f5cacee12f6dfb8'


def iris_one(app):
    image = app/'!RunImage,e1f'
    return (app.is_dir() and not app.is_symlink() and image.is_file()
            and (app/'!Run2,feb').is_file() and (app/'!Run,feb').is_file()
            and not (app/'Runtime').exists()
            and hashlib.sha256(image.read_bytes()).hexdigest() == IRIS1_SHA)


def restore_iris_banner(app, artwork):
    damaged = {
        'Sprites,ff9': '9b727b1f1cbdee6fdd7654cf84f594b3e8e0712e15247c3a95928c013eb557cc',
        'banner,ff9': 'd3e20841834a3644eefb2c40621ba7bdfc1bd2a86f9506351e0840b39bbd9b6c',
    }
    for leaf, digest in damaged.items():
        path = app/'BannerLoad'/leaf
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            continue
        if not artwork:
            raise ValueError('Damaged Iris 1 banner. Set A15_IRIS1_BANNER to the original sprite file')
        data = Path(artwork).read_bytes()
        if hashlib.sha256(data).hexdigest() != '520bbde80bb202dcda7b060df0097312503a40c8d05f0c6913e3d4c48e697ffd':
            raise ValueError('Unexpected Iris 1 banner')
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError('Unsafe Iris banner path')
        path.write_bytes(data)


def add_iris_one(root, src):
    if (root.name != 'HostFS-Default' or root.is_symlink() or (root/'Apps').is_symlink()
            or not (root/'!Boot').is_dir() or not iris_one(src)
            or any(p.is_symlink() for p in src.rglob('*'))):
        raise ValueError('Expected generated bundle and verified Iris 1.40a application')
    shutil.copytree(src, root/'Apps/!Iris', ignore=shutil.ignore_patterns('.DS_Store','._*'))
    restore_iris_banner(root/'Apps/!Iris', os.getenv('A15_IRIS1_BANNER'))


def excluded(name, allow_one=False):
    if allow_one and (name == 'HostFS/Apps/!Iris' or name.startswith('HostFS/Apps/!Iris/')):
        return False
    parts = name.rstrip('/').split('/')
    return any(APP.fullmatch(part) for part in parts) or parts[-1].casefold() in {
        'irisjobs,feb', 'irisjobs'
    }


def filtered(name, data):
    if name.split('/')[-1].casefold() in ('pinboard,feb', 'pinboard'):
        return b''.join(line for line in data.splitlines(True) if not PIN.match(line))
    return data


def clean_bundle(root):
    if root.is_symlink() or root.name != 'HostFS-Default' or not (root / '!Boot').is_dir():
        raise ValueError('Expected a generated bundle HostFS-Default')
    for path in list(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Unexpected link in disc seed: {path}')
        if not path.exists():
            continue  # an excluded parent was already removed
        if path == root/'Apps/!Iris' and iris_one(path):
            continue
        if excluded(path.name):
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        elif path.name.casefold() in ('pinboard,feb', 'pinboard') and path.is_file():
            old = path.read_bytes()
            new = filtered(path.name, old)
            if new != old:
                path.write_bytes(new)


DIRECT = """!BASIC !CashBook !CloseUp !Director !Fireworkz !GraphTask !Maestro
!NetSurf !Organizer !PackMan !PipeDream !SciCalc !Squash !Store !XChars""".split()


def add_direct(root, source):
    """Import just the distribution Apps, never its boot tree or machine settings."""
    apps = root / 'Apps'
    if root.name != 'HostFS-Default' or root.is_symlink() or apps.is_symlink() or not (root/'!Boot').is_dir():
        raise ValueError('Expected generated HostFS-Default')
    for name in DIRECT:
        src = source / 'Apps' / name
        if not (src/'!Run,feb').is_file() or src.is_symlink() or any(p.is_symlink() for p in src.rglob('*')):
            raise ValueError(f'Invalid Direct application: {src}')
    apps.mkdir(exist_ok=True)
    for name in DIRECT:
        dest = apps/name
        if not dest.exists():
            shutil.copytree(source/'Apps'/name, dest,
                            ignore=shutil.ignore_patterns('.DS_Store','._*'))


if __name__ == '__main__':
    if len(sys.argv) == 3:
        add_direct(Path(sys.argv[1]), Path(sys.argv[2]))
    clean_bundle(Path(sys.argv[1]))
