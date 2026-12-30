# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
"""Summarise A15_VIDEO_TRACE timestamps separately per decoder session, including pauses."""
import re
import sys
from pathlib import Path

def report(label, intervals):
    if not intervals:
        return
    values = sorted(intervals)
    print(f"  {label} ({len(values)}) median {values[len(values)//2]:.2f} ms,"
          f" max {values[-1]:.2f} ms, over 100ms {sum(v > 100 for v in values)}")

def summarize(text):
    for segment in text.split("A15Video id=")[1:]:
        print(segment.splitlines()[0])
        calls = [(int(a), int(b)) for a, b in re.findall(
            r"^IrisSubmit .* start_us=(\d+) end_us=(\d+)", segment, re.M)]
        report("VideoToolbox submit", [(b-a)/1000 for a,b in calls])
        report("between submissions", [(c-b)/1000 for (_,b),(c,_) in zip(calls,calls[1:])])
        # A final stalled submission has no following pair. Sample timestamps
        # share the host monotonic clock with IrisSubmit, unlike MetalVideo.
        samples = re.findall(r"^Sample (\d+) ", segment, re.M)
        if calls and samples and int(samples[-1]) > calls[-1][1]:
            tail = (int(samples[-1])-calls[-1][1])/1e6
            print(f"  observed {tail:.3f}s after last submission with no further input")
        for name, pattern, scale in [
            ("delivery", r"^IrisVideo .* delivered=1 end_us=(\d+)", .001),
            ("Metal presentation", r"^MetalVideo \d+ ([0-9.]+)", 1000)]:
            times = sorted(float(t)*scale for t in re.findall(pattern,segment,re.M) if float(t)>0)
            report(name+" intervals", [b-a for a,b in zip(times,times[1:])])
            if len(times)<2:
                print(f"  {len(times)} {name} events recorded, rate unavailable")
            elif times[-1]>times[0]:
                seconds = (times[-1]-times[0])/1000
                print(f"  {len(times)} {name} events in {seconds:.2f}s, {(len(times)-1)/seconds:.2f}/s")

if __name__ == "__main__":
    summarize(Path(sys.argv[1]).read_text(errors="replace"))
