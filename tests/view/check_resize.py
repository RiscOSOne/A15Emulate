# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
"""Create a single VP9 track with in-band size changes and verify a traced playback."""
import argparse
import base64
from pathlib import Path
import re
import subprocess
import tempfile

sizes = ["1280x720", "426x240", "1920x1080", "1280x720"]

def generate(path):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for size in dict.fromkeys(sizes):
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            f"testsrc2=size={size}:rate=30", "-t", "5", "-an",
                            "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8",
                            "-threads", "5", "-row-mt", "1", "-g", "60", "-b:v", "480k",
                            size+".webm"], cwd=tmp, check=True)
        (root/"list").write_text("".join(f"file {s}.webm\n" for s in sizes))
        subprocess.run(["ffmpeg","-v","error","-f","concat","-i","list","-c","copy","switch.webm"],
                       cwd=tmp, check=True)
        encoded = base64.b64encode((root/"switch.webm").read_bytes()).decode()
    path.write_text("""<!doctype html><body style="background:black;color:white">
<pre id="msg">Loading</pre><video autoplay muted width="1056" height="594"></video>
<script>
const v=document.querySelector('video'), m=new MediaSource();
v.src=URL.createObjectURL(m);
m.onsourceopen=()=>{
    const b=m.addSourceBuffer('video/webm; codecs="vp9"');
    b.onupdateend=()=>m.endOfStream();
    const raw=atob('"""+encoded+"""'), bytes=new Uint8Array(raw.length);
    for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
    b.appendBuffer(bytes);
    v.play();
};
setInterval(()=>msg.textContent=v.currentTime+' '+v.videoWidth+'x'+v.videoHeight+' '+v.error,250);
</script>""")

def check(path):
    log=path.read_text(errors="replace")
    sessions=re.split(r"^A15Video id=\d+ codec=VP9 size=(\d+x\d+) hardware=1$", log, flags=re.M)
    if sessions[1::2]!=sizes or "IrisVideo failed" in log or "delivered=0" in log:
        raise SystemExit("Unexpected decoder sessions or failed delivery")
    if re.findall(r"^VP9 resize (\d+x\d+)", log, re.M)!=sizes[1:]:
        raise SystemExit("In-band resize path was not exercised")
    for size,part in zip(sizes,sessions[2::2]):
        frames=re.findall(r"^IrisVideo 2 ctx=\w+ frame=(\d+) delivered=1",part,re.M)
        plane=part.partition("Plane caps lr=")[2]
        shown=[float(t) for t in re.findall(r"^MetalVideo \d+ ([\d.]+)",plane,re.M) if float(t)>0]
        if (list(map(int,frames))!=list(range(1,151)) or not plane or
                "size="+size+" " not in plane.splitlines()[0] or not shown):
            raise SystemExit(f"Failed {size} with {len(frames)} deliveries and {len(shown)} presentations")
        print(size, len(frames), "delivered,",len(shown),"presented")
    print("PASS decoder and plane transitions. Inspect colour bars separately.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["generate","check"])
    parser.add_argument("path",type=Path)
    args=parser.parse_args()
    (generate if args.command=="generate" else check)(args.path)
