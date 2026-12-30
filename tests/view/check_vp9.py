# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
"""Generate a silent VP9 alternate-reference test page or check an isolated viewer trace."""
import argparse
import base64
from pathlib import Path
import re
import subprocess
import tempfile

def generate(path):
    with tempfile.TemporaryDirectory() as tmp:
        for number in (1, 2):
            subprocess.run([
                'ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i',
                'testsrc2=size=640x360:rate=30:duration=5', '-an', '-c:v', 'libvpx-vp9',
                '-threads', '3', '-b:v', '650k', '-g', '60', '-lag-in-frames', '25',
                '-auto-alt-ref', '1', '-speed', '4', '-pass', str(number),
                '-passlogfile', 'stats', '-f', 'webm', str(number)+'.webm'
            ], cwd=tmp, check=True)
        encoded = base64.b64encode((Path(tmp)/'2.webm').read_bytes()).decode()
    with path.open('x') as f:
        f.write('''<!-- Copyright (c) RISC OS Technologies 2026. All rights reserved. -->
<!-- SPDX-License-Identifier: CDDL-1.0 -->
<title>VP9 reference frames</title><p id="status">Playing 150 frames</p>
<video muted autoplay playsinline controls
onended="document.querySelector('p').textContent='Ended at '+this.currentTime"
onerror="document.querySelector('p').textContent=this.error.message"
src="data:video/webm;base64,'''+encoded+'"></video>')

def check(path):
    log = path.read_text(errors='replace')
    if not re.search(r'codec=VP9 size=640x360 hardware=1', log):
        raise SystemExit('Missing hardware VP9 session')
    hidden = log.count('IrisVideo hidden VP9')
    visible = re.findall(r'IrisVideo 2 ctx=\w+ frame=(\d+) delivered=1', log)
    if not hidden or list(map(int, visible)) != list(range(1,151)) or 'delivered=0' in log or 'IrisVideo failed' in log:
        raise SystemExit(f'FAIL with {hidden} references and {len(visible)} visible frames')
    shown = {s for s,t in re.findall(r'MetalVideo (\d+) ([0-9.]+)',log) if float(t)>0}
    if not shown:
        raise SystemExit('No Metal presentation')
    print(f'PASS decoding 150 frames, {hidden} hidden references, {len(shown)} presented')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['generate','check'])
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    (generate if args.action=='generate' else check)(args.path)
