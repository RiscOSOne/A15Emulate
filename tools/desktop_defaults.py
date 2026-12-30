# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
"""Update A15's own single-mode definitions and the Shield Align icon."""
from pathlib import Path
import struct
import sys

MODES = [(640,480),(800,600),(1024,768),(1280,720),(1280,800),(1280,1024),
         (1440,900),(1600,900),(1680,1050),(1920,1080),(1920,1200),
         (2560,1440),(2560,1600),(3200,1800),(3840,2160)]


def monitor(title):
    body = ['# Copyright (c) RISC OS Technologies 2026. All rights reserved.',
            'file_format:1', 'monitor_title:'+title]
    for w,h in MODES:
        rate = round((w+160)*(h+41)*60/1000)
        body.extend(['startmode', f'mode_name:{w} x {h}', f'x_res:{w}', f'y_res:{h}',
                     f'pixel_rate:{rate}', f'h_timings:32,80,0,{w},0,48',
                     f'v_timings:5,33,0,{h},0,3','sync_pol:0','endmode'])
    return ('\n'.join(body)+'\n').encode('ascii')


def align(data):
    # Shield's puzzle is 40x40, but the 22 record specifies 40 x 386 dpi.
    # Change only the DPI fields. Keep format, alpha, sprite name and image.
    buf = bytearray(data)
    count, start, end = struct.unpack_from('<III', data)
    off = start-4
    for _ in range(count):
        size,name = struct.unpack_from('<I12s', data, off)
        if size < 44 or off+size > len(data):
            raise ValueError('Invalid sprite area')
        if name.rstrip(b'\0').lower() == b'co_alignex':
            if struct.unpack_from('<I', data, off+40)[0] == 0xb0608051:
                struct.pack_into('<I',buf,off+40,0xb01680b5)
        off += size
    if off != end-4:
        raise ValueError('Invalid sprite end')
    return bytes(buf)


def high_density(data):
    # The 11 set is double resolution. Some 74px icons are still marked
    # 90 dpi, so Wimp draws them at double size and clips the icon bar.
    buf = bytearray(data)
    count, start, end = struct.unpack_from('<III', data)
    off = start-4
    for _ in range(count):
        size = struct.unpack_from('<I',data,off)[0]
        if size < 44 or off+size > len(data):
            raise ValueError('Invalid sprite area')
        w,h = struct.unpack_from('<II',data,off+16)
        if (w,h) in ((73,73),(83,83)) and struct.unpack_from('<I',data,off+40)[0]==0xb01680b5:
            struct.pack_into('<I',buf,off+40,0xb02d0169)
        off += size
    if off != end-4:
        raise ValueError('Invalid sprite end')
    return bytes(buf)


def choices_launcher(root):
    choices = root/'!Choices'
    if not choices.is_dir() or choices.is_symlink():
        return
    if any(f.name.casefold().split(',')[0]=='!run' for f in choices.iterdir()):
        return
    with (choices/'!Run,feb').open('xb') as f:
        f.write(b'| Copyright (c) RISC OS Technologies 2026. All rights reserved.\n'
                b'| SPDX-License-Identifier: CDDL-1.0\nFiler_OpenDir <Obey$Dir>\n')


def update(root):
    choices_launcher(root)
    startup = root/'!Choices/Boot/PreDesk/Configure/!Run,feb'
    if startup.is_file():
        data = startup.read_bytes()
        if b'PreDesk$Configure' not in data and b'Run <Obey$Dir>.Monitor' in data:
            startup.write_bytes(data.replace(b'Run <Obey$Dir>.Monitor',
                b'Set PreDesk$Configure <Obey$Dir>.Monitor\nRun <PreDesk$Configure>'))
    theme = root/'!Boot/Resources/!ThemeDefs/Themes/Shield/Sprites11,ff9'
    if theme.is_file():
        old = theme.read_bytes()
        new = high_density(old)
        if old != new:
            theme.write_bytes(new)

    for name,title in [('!Boot/Resources/Configure/Monitors/CoreV5,fff','CoreV5'),
                       ('!Choices/Boot/A15HiDPI,fff','A15 Retina')]:
        path = root/name
        if path.is_file() and path.read_bytes().count(b'\nstartmode') == 1 and b'monitor_title:'+title.encode() in path.read_bytes():
            path.write_bytes(monitor(title))
    for name in ['!Boot/RO500Hook/Res/Configure/!AlExSetup/Shield/CoSprite22,ff9',
                 '!Boot/Resources/!ThemeDefs/Themes/Shield/Sprites22,ff9']:
        path = root/name
        if path.is_file():
            old = path.read_bytes()
            new = align(old)
            if old != new:
                path.write_bytes(new)


if __name__ == '__main__':
    update(Path(sys.argv[1]))
