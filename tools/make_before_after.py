#!/usr/bin/env python3
"""Create a clean Before (Original RAW) vs After (Auto-Graded) side-by-side JPEG."""

import subprocess
import sys
from pathlib import Path

def make_pair(raw_path: Path, final_jpg: Path, out_jpg: Path) -> None:
    tmp_orig = out_jpg.with_suffix(".orig.png")
    subprocess.run(
        ["rawcat", "--stdout-png", "-w", "1024", "--no-cache", str(raw_path)],
        stdout=open(tmp_orig, "wb"),
        check=True,
    )
    tmp_cmp = out_jpg.with_suffix(".cmp.png")
    subprocess.run(
        ["rawcat", "--compare", "--stdout-png", "-w", "1800", str(tmp_orig), str(final_jpg)],
        stdout=open(tmp_cmp, "wb"),
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_cmp), "-q:v", "2", str(out_jpg)],
        check=True,
    )
    tmp_orig.unlink(missing_ok=True)
    tmp_cmp.unlink(missing_ok=True)

if __name__ == "__main__":
    make_pair(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
