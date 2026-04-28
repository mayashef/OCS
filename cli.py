"""
Command-line entry point for the per-session channel quality pipeline.

Examples
--------
Auto-detect latest session and block, default event-derived bounds:
    python cli.py

Specific session, default bounds:
    python cli.py --date 20251225_1 --block 1

Open the stability GUI to pick t_start / t_end by clicking:
    python cli.py --date 20251225_1 --block 1 --gui

Manual bounds in seconds from recording start (skips GUI):
    python cli.py --date 20251225_1 --block 1 --t-start 15 --t-end 420

Only the start (or only the end) overridden, other bound auto-derived:
    python cli.py --date 20251225_1 --block 1 --t-start 30

Run the pipeline AND open the HTML viewer with the resulting CSV pre-loaded:
    python cli.py --date 20251225_1 --block 1 --viewer

Skip the pipeline and just open the HTML viewer for an existing CSV:
    python cli.py --date 20251225_1 --block 1 --viewer-only
"""

import argparse
import sys
import time
from pathlib import Path


def _format_elapsed(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {sec:.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m {sec:.1f}s"


def _build_parser():
    p = argparse.ArgumentParser(
        description="Run the per-session BCI channel quality pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--date", "-d", default=None,
        help="Recording directory name (e.g. 20251225_1). "
             "If omitted, auto-detects the latest session in RECORDING_BASE_PATH.",
    )
    p.add_argument(
        "--block", "-b", type=int, default=None,
        help="Block number. If omitted, auto-detects the highest "
             "cond_block_X in the date directory.",
    )
    p.add_argument(
        "--gui", action="store_true",
        help="Open the stability heatmap GUI to click-pick t_start / t_end "
             "before running the pipeline. Mutually exclusive with --t-start "
             "and --t-end.",
    )
    p.add_argument(
        "--t-start", dest="t_start", type=float, default=None,
        help="Manual analysis-window start, in seconds from recording start. "
             "Overrides the event-log-derived default.",
    )
    p.add_argument(
        "--t-end", dest="t_end", type=float, default=None,
        help="Manual analysis-window end, in seconds from recording start. "
             "Overrides the event-log-derived default.",
    )
    p.add_argument(
        "--viewer", action="store_true",
        help="After the pipeline run, start a local HTTP server and open the "
             "channel-selector HTML viewer in the browser with the resulting "
             "CSV auto-loaded. Blocks until Ctrl+C.",
    )
    p.add_argument(
        "--viewer-only", action="store_true",
        help="Skip the pipeline; just open the viewer for the existing CSV "
             "of the given session/block (or the latest one if --date / "
             "--block are omitted).",
    )
    p.add_argument(
        "--port", type=int, default=0,
        help="TCP port for the local viewer server. 0 = OS picks an "
             "ephemeral port.",
    )
    return p


def _resolve_session(date_dir, block):
    """Resolve auto-detected date/block so we know what CSV to point the
    viewer at (and so the pipeline and viewer agree)."""
    import config
    import data_loader
    base_path = Path(config.RECORDING_BASE_PATH)
    if date_dir is None:
        date_dir, auto_block = data_loader.find_latest_session(base_path)
        if block is None:
            block = auto_block
    elif block is None:
        block = data_loader.find_latest_block(base_path / date_dir)
    return date_dir, int(block)


def main(argv=None):
    t0 = time.perf_counter()
    args = _build_parser().parse_args(argv)

    if args.gui and (args.t_start is not None or args.t_end is not None):
        print("ERROR: --gui cannot be combined with --t-start / --t-end.",
              file=sys.stderr)
        return 2
    if args.viewer and args.viewer_only:
        print("ERROR: --viewer and --viewer-only are mutually exclusive.",
              file=sys.stderr)
        return 2
    if args.viewer_only and (args.gui or args.t_start is not None
                             or args.t_end is not None):
        print("ERROR: --viewer-only cannot be combined with --gui / "
              "--t-start / --t-end (no pipeline runs in viewer-only mode).",
              file=sys.stderr)
        return 2

    import viewer

    if args.viewer_only:
        date_dir, block = _resolve_session(args.date, args.block)
        csv_path = viewer.csv_path_for(date_dir, block)
        if not csv_path.exists():
            print(f"ERROR: CSV not found for {date_dir} block {block}: "
                  f"{csv_path}\nRun the pipeline first.", file=sys.stderr)
            return 1
        print(f"Elapsed before opening viewer: "
              f"{_format_elapsed(time.perf_counter() - t0)}")
        viewer.serve_viewer(csv_path, port=args.port)
        return 0

    if args.gui:
        import stability
        result = stability.run_with_stability_gui(args.date, args.block)
        if result is None:
            return 1
    else:
        # Resolve up-front so we know what CSV to serve afterwards.
        date_dir, block = _resolve_session(args.date, args.block)
        import run_pipeline_per_session
        run_pipeline_per_session.run_online_pipeline(
            date_dir=date_dir,
            block=block,
            t_start_sec=args.t_start,
            t_end_sec=args.t_end,
        )

    if not args.viewer:
        print(f"Total elapsed: {_format_elapsed(time.perf_counter() - t0)}")
        return 0

    date_dir, block = _resolve_session(args.date, args.block)
    csv_path = viewer.csv_path_for(date_dir, block)
    if not csv_path.exists():
        print(f"WARNING: expected CSV not found at {csv_path}; "
              f"viewer will start but auto-load may fail.", file=sys.stderr)
    print(f"Elapsed before opening viewer: "
          f"{_format_elapsed(time.perf_counter() - t0)}")
    viewer.serve_viewer(csv_path, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
