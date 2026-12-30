# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
import hashlib
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
from disc_contents import clean_bundle, DIRECT, add_direct, iris_one, excluded, add_iris_one
from desktop_defaults import update, monitor, high_density, align
import struct

PIN = b'Pinboard\r\nX Pin Boot:^.Utilities.A15Jobs.!Cores 114 1912\r\n'
OLD = PIN + b'X Pin Boot:^.Apps.!Iris 119 1759\r\n'


class DiscTest(unittest.TestCase):
    def test_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'HostFS-Default'
            (root / '!Boot').mkdir(parents=True)
            (root / 'Apps/!Iris/Runtime').mkdir(parents=True)
            (root / 'Apps/!IrisTools').mkdir()
            (root / 'Pinboard,feb').write_bytes(OLD)
            (root / 'IrisJobs,feb').touch()
            clean_bundle(root)
            clean_bundle(root)
            self.assertEqual((root / 'Pinboard,feb').read_bytes(), PIN)
            self.assertFalse((root / 'IrisJobs,feb').exists())
            self.assertEqual(list((root / 'Apps').iterdir()), [root / 'Apps/!IrisTools'])

    def test_legacy_iris(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp)/'!Iris'
            src.mkdir()
            for leaf in ('!RunImage,e1f','!Run,feb','!Run2,feb'):
                (src/leaf).write_bytes(b'legacy')
            self.assertFalse(iris_one(src))
            root = Path(temp)/'HostFS-Default'
            (root/'!Boot').mkdir(parents=True)
            with patch('disc_contents.IRIS1_SHA',hashlib.sha256(b'legacy').hexdigest()):
                add_iris_one(root,src)
                clean_bundle(root)
                app = root/'Apps/!Iris'
                self.assertTrue(iris_one(app))
                self.assertFalse(excluded('HostFS/Apps/!Iris/!RunImage,e1f',True))
                self.assertTrue(excluded('HostFS/ROdirect/Apps/!Iris/!Run,feb',True))
                self.assertTrue(excluded('HostFS/Apps/!Iris2/!Run,feb',True))
                (app/'Runtime').mkdir()
                clean_bundle(root)
                self.assertFalse(app.exists())

    def test_direct(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp)
            root = src/'HostFS-Default'
            (root/'!Boot').mkdir(parents=True)
            for name in DIRECT + ['!Iris2', '!IrisRAM']:
                app = src/'Apps'/name
                app.mkdir(parents=True)
                (app/'!Run,feb').write_bytes(b'run')
            add_direct(root, src)
            (root/'Apps/!NetSurf/!Run,feb').write_bytes(b'newer')
            add_direct(root, src)
            self.assertEqual({p.name for p in (root/'Apps').iterdir()}, set(DIRECT))
            self.assertEqual((root/'Apps/!NetSurf/!Run,feb').read_bytes(), b'newer')

    def test_choices(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app = root/'!Choices'
            app.mkdir()
            update(root)
            launcher = app/'!Run,feb'
            self.assertEqual(launcher.read_bytes().splitlines()[-1], b'Filer_OpenDir <Obey$Dir>')
            launcher.write_bytes(b'custom')
            update(root)
            self.assertEqual(launcher.read_bytes(), b'custom')

    def test_desktop(self):
        self.assertEqual(monitor('CoreV5').count(b'startmode'), 15)
        for dimension,mode,expected,convert in [(40,0xb0608051,0xb01680b5,align),
                (74,0xb01680b5,0xb02d0169,high_density),(84,0xb01680b5,0xb02d0169,high_density)]:
            data = struct.pack('<IIII12sII16xI4s',1,16,64,48,b'co_alignex',
                               dimension-1,dimension-1,mode,b'rgba')
            self.assertEqual(convert(convert(data)),data[:-8]+struct.pack('<I',expected)+b'rgba')

    def test_windows_archive(self):
        package = runpy.run_path(str(TOOLS / 'package-windows-arm64.py'))
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'Test.zip'
            records = [('HostFS/Apps/!Iris/Payload,ffd', b'old', None),
                       ('HostFS/ROdirect/Apps/!IRIS2/!Run,feb', b'run', None),
                       ('HostFS/ROdirect/!Iris 2/!Boot,feb', b'boot', None),
                       ('HostFS/PreDesk/IrisJobs,feb', b'vars', None),
                       ('HostFS/Pinboard,feb', OLD, hashlib.sha256(OLD).hexdigest())]
            with patch.dict(package['main'].__globals__, inputs=lambda *args: records), \
                 patch.object(sys, 'argv', ['pack', '.', '.', '.', '.', str(target)]):
                package['main']()
            with zipfile.ZipFile(target) as z:
                pin = 'A15Emulate/HostFS/Pinboard,feb'
                hashes = 'A15Emulate/SHA256SUMS.txt'
                self.assertEqual(set(z.namelist()), {pin, hashes})
                self.assertEqual(z.read(pin), PIN)
                self.assertIn(hashlib.sha256(PIN).hexdigest().encode(), z.read(hashes))


if __name__ == '__main__':
    unittest.main()
