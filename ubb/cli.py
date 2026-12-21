import argparse
from datetime import datetime
import os
from pathlib import Path

import cv2

from .data import ROBOT, fetch, import_dense
from .runner import evaluate, run


def main():
    cv2.setNumThreads(2)
    home = Path(os.environ.get("UBB_HOME", Path(__file__).resolve().parents[2] / "ubb-storage"))
    parser = argparse.ArgumentParser(prog="ubb")
    parser.add_argument("--data", type=Path, default=home / "data")
    parser.add_argument("--output", type=Path, default=home / "outputs")
    parser.add_argument("--weights", type=Path, default=home / "weights")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="Download pinned CodeVideoBench media").add_argument("--case", default=ROBOT)
    sub.add_parser("import-dense", help="Import rendered labels").add_argument("folder", nargs="+", type=Path)
    sub.add_parser("score", help="Re-evaluate a run without generation").add_argument("run", type=Path)
    sub.add_parser("audit-h3", help="Verify released references and committed history").add_argument("run", type=Path)
    bench = sub.add_parser("run", help="Generate, evaluate and report")
    bench.add_argument("--case", nargs="+", default=[ROBOT])
    bench.add_argument("--seed", type=int, nargs="+", default=[123])
    bench.add_argument("--name", default=datetime.now().strftime("run-%Y%m%d-%H%M%S"))
    bench.add_argument("--model", default="flow", help="flow, h3, or module:factory")
    bench.add_argument("--endpoint", default=os.environ.get("UBB_H3", "http://127.0.0.1:30000/v1"))
    bench.add_argument("--steps", type=int, default=20)
    bench.add_argument("--chunk", type=int, help="Frames per request (default: 62 for H3, 1 otherwise)")
    bench.add_argument("--history", type=int, default=2)
    bench.add_argument("--history-video", type=Path)
    bench.add_argument("--updates", type=Path, help="JSON frame index -> replacement RGB prompt")
    bench.add_argument("--frames", type=int)
    bench.add_argument("--threshold", type=int, default=64)
    bench.add_argument("--rgb-only", action="store_true")
    bench.add_argument("--full", action="store_true", help="864x480 (always used by H3)")
    args = parser.parse_args()
    if args.cmd == "fetch":
        fetch(args.data, args.case)
    elif args.cmd == "import-dense":
        for folder in args.folder:
            import_dense(folder, args.data)
    elif args.cmd == "score":
        from .report import report
        for config in sorted(args.run.glob("*/*/config.json")):
            evaluate(args.data, config.parent)
        report(args.run)
    elif args.cmd == "audit-h3":
        from .audit import audit_h3
        from .media import dump
        configs = sorted(args.run.glob("*/*/config.json"))
        if not configs:
            parser.error("No run configurations found")
        for config in configs:
            checks = audit_h3(args.data, config.parent)
            dump(config.with_name("audit.json"), checks)
            print(f"{config.parent}: {len(checks)} requests verified")
    else:
        if args.chunk is None:
            args.chunk = 62 if args.model == "h3" else 1
        run(args)
