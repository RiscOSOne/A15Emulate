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
from disc_contents import clean_bundle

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
