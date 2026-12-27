#!/usr/bin/env python3
"""CLI entrypoint to generate all M07 real-data showcase deliverables.

Produces:
- ``<assets-dir>/m07_error_hpl_delay.svg`` (committed)
- ``<assets-dir>/urbannav_replay_demo.gif`` (committed, < 2.0 MB)
- ``<release-dir>/fgo_integrity_report_6p.pdf`` (gitignored, exact 6 pages)
- ``<release-dir>/fgo_integrity_slides_10p.pdf`` (gitignored, exact 10 pages)
- ``<release-dir>/fgo_integrity_demo_75s.mp4`` (gitignored, exact 75.0 s H.264)
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _m07_common import ROOT, load_bench_bundle  # noqa: E402
from _m07_report_pdf import build_report_6p_pdf  # noqa: E402
from _m07_slides_pdf import build_slides_10p_pdf  # noqa: E402
from _m07_video import build_demo_75s_mp4  # noqa: E402
from _m07_visuals import build_error_hpl_delay_svg, build_urbannav_replay_gif  # noqa: E402


def _default_ffmpeg_bin() -> str | None:
    local_bin = Path("/home/azut25r/.local/bin/ffmpeg")
    if local_bin.exists():
        return str(local_bin)
    return shutil.which("ffmpeg")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build M07 real-data visuals, PDFs, and demo reel."
    )
    parser.add_argument("--bench-dir", type=Path, default=ROOT / "runs" / "m06_bench")
    parser.add_argument(
        "--gt-tum",
        type=Path,
        default=ROOT / "data" / "mcap" / "urbannav_hk_medium" / "gt_enu.tum",
    )
    parser.add_argument(
        "--trace-csv",
        type=Path,
        default=ROOT / "data" / "mcap" / "urbannav_hk_medium" / "m02_trace.csv",
    )
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "docs" / "assets")
    parser.add_argument("--release-dir", type=Path, default=ROOT / "runs" / "m07_release")
    parser.add_argument("--ffmpeg-bin", type=str, default=_default_ffmpeg_bin())
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--skip-pdfs", action="store_true")
    parser.add_argument("--skip-gif", action="store_true")
    args = parser.parse_args()

    data = load_bench_bundle(args.bench_dir, args.gt_tum, args.trace_csv)

    svg_path = args.assets_dir / "m07_error_hpl_delay.svg"
    build_error_hpl_delay_svg(data, svg_path)
    print(f"Wrote SVG: {svg_path}")

    if not args.skip_gif:
        gif_path = args.assets_dir / "urbannav_replay_demo.gif"
        build_urbannav_replay_gif(data, gif_path)
        print(f"Wrote GIF: {gif_path} ({gif_path.stat().st_size / 1024.0:.1f} KiB)")

    if not args.skip_pdfs:
        report_pdf = args.release_dir / "fgo_integrity_report_6p.pdf"
        build_report_6p_pdf(data, report_pdf)
        print(f"Wrote 6-page report PDF: {report_pdf}")

        slides_pdf = args.release_dir / "fgo_integrity_slides_10p.pdf"
        build_slides_10p_pdf(data, slides_pdf)
        print(f"Wrote 10-page slides PDF: {slides_pdf}")

    if not args.skip_video:
        if not args.ffmpeg_bin:
            raise RuntimeError("ffmpeg binary not found; pass --ffmpeg-bin or --skip-video.")
        mp4_path = args.release_dir / "fgo_integrity_demo_75s.mp4"
        build_demo_75s_mp4(data, mp4_path, args.ffmpeg_bin)
        print(f"Wrote 75 s demo MP4: {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
