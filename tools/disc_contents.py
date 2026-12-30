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


def add_filecore(app, source):
    """Add the supplied FileCore 2.78 formatter without changing the original kit."""
    files = {}
    for name, digest in {
        '!RunImage,ffb': '97f06b861a152c333c17511e40eb550aa0ef7fd51b08ccc358c47b33ff72410e',
        'Messages,fff': '50030e17d628bdaf00be07b550a1b64758e71c3af8d3e382db8d3eb8f14ea78c',
        '!Help,fff': 'c69a674ef073077cab29ed4d0b5c30a5791557f0ceebb0e3493ba3ba8b1c4ca6',
    }.items():
        files[name] = (source/name).read_bytes()
        if hashlib.sha256(files[name]).hexdigest() != digest:
            raise ValueError(f'Unexpected FileCore HForm file: {name}')
    basic = files['!RunImage,ffb'].replace(b'HForm$Dir', b'HFormLegacy$Dir')
    basic = basic.replace(b'119autoreply$=FNreadvarval("HForm$Autoreply")', b'119autoreply$=""')
    if b'HForm$Autoreply' in basic or b'119autoreply$=""' not in basic:
        raise ValueError('FileCore input must be interactive')
    files['!RunImage,ffb'] = basic
    launcher = Path(__file__).parent/'hform'
    (app/'Legacy').mkdir()
    for name, content in files.items():
        (app/'Legacy'/name).write_bytes(content)
    (app/'!Run,feb').rename(app/'Manager,feb')
    for name in ('Choose,ffb', '!Run,feb'):
        shutil.copyfile(launcher/name, app/name)
    help_file = app/'!Help'
    help_file.write_bytes((launcher/'Help').read_bytes() + b'\n' + help_file.read_bytes())


def add_hform(root, source):
    """Import a prepared ARM32 HForm kit only into a generated disc."""
    pre = root/'!Choices/Boot/PreDesk'
    app = root/'Utilities/!HForm'
    if (root.name != 'HostFS-Default' or not pre.is_dir() or not (root/'!Boot').is_dir()
            or any(p.is_symlink() for p in (root, root/'!Choices', pre.parent, pre, app.parent, app, source))
            or any(p.is_symlink() for p in source.rglob('*'))):
        raise ValueError('Expected generated disc and a link-free HForm kit')
    checks = {
        '!RunImage,ff8': '38648927434501b91ecd09989d712d148eda4c8450ee155bbe82102a96238bdc',
        'Res,fae': 'b4fa2ed644ad027ba89a636384fd1a9c467d1450a7a15a3aa390e6af38fbe5c6',
        'Modules/BlockDevices,ffa': '5de2e7be3deb3e584d04975be00d11f82352e3ef293d64f43fd8ff0912a6096f',
        'Modules/BDSCSI,ffa': '0ecba1bbcab78e5b7f7ec304fe89fb147e2cc2afc9a879cd2e2a116ee6460fed',
        'Tbx32/Window,ffa': 'e6b8d1b335a062b4031240174540e3a5c5e58bac4d9f2be1ee8d8d6ef36d9426',
        'Tbx32/UnplugTbox,ffb': 'b73e4454580cff7195020c6346dff7b5bcd72361b18b9e79bfc649cb99db0bf8',
    }
    for name, digest in checks.items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected HForm dependency: {name}')
    for name in ('!Boot,feb', '!Run,feb', 'Messages', 'LICENSE-Apache-2.0',
                 'Tbx32/ProgressBar,ffa', 'Tbx32/SpriteGrid,ffa', 'Tbx32/PartitionBar,ffa'):
        if not (source/name).is_file():
            raise ValueError(f'Missing HForm file: {name}')
    if any(p.name.lower().split(',')[0] in ('unitoolbox', 'unplugtbox') for p in pre.iterdir()):
        raise ValueError('Existing Toolbox setup in seed')
    shutil.copytree(source, app, ignore=shutil.ignore_patterns('.DS_Store', '._*'))
    if os.getenv("A15_FILECORE_HFORM"):
        add_filecore(app, Path(os.environ["A15_FILECORE_HFORM"]))
    with (pre/'UniToolbox,feb').open('xb') as out:
        out.write(b'| Copyright (c) RISC OS Technologies 2026. All rights reserved.\n'
                  b'| SPDX-License-Identifier: CDDL-1.0\n'
                  b'Set UnplugTbox$Dir HostFS3:$.Utilities.!HForm.Tbx32\n'
                  b'BASIC -quit <UnplugTbox$Dir>.UnplugTbox\n')


if __name__ == '__main__':
    if len(sys.argv) == 3:
        add_direct(Path(sys.argv[1]), Path(sys.argv[2]))
    clean_bundle(Path(sys.argv[1]))
    if os.getenv("A15_HFORM_KIT"):
        add_hform(Path(sys.argv[1]), Path(os.environ["A15_HFORM_KIT"]))
