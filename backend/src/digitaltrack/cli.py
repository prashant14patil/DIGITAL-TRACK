"""Command line (plan 2026-12-07): dt scan-run | scan-fuse | scan-fit | scan-measure | scan-report | scan-validate | serve |
inspect-upload. Pipeline: docs/bodyscan_pipeline.md."""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_serve(args) -> int:
    import ipaddress

    import uvicorn

    from .api.app import create_app

    try:
        loopback = ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = args.host == "localhost"
    if not loopback:
        print(f"WARNING: binding to {args.host} exposes body-scan uploads to the network (no authentication).")
    uvicorn.run(create_app(args.data_dir), host=args.host, port=args.port)
    return 0


def _cmd_inspect_upload(args) -> int:
    from .rgbd.upload import UploadIntegrityError, UploadNotReady, inventory, open_finalized_upload

    try:
        up = open_finalized_upload(args.upload)
    except (UploadNotReady, UploadIntegrityError) as e:
        print(f"cannot inspect: {e}")
        return 1
    inv = inventory(up)
    text = json.dumps(inv, indent=2)
    if args.json:
        from pathlib import Path
        Path(args.json).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    else:
        print(text)
    return 0


def _cmd_scan_fuse(args) -> int:
    import dataclasses

    from .bodyscan.pipeline import RunParams, run_stray
    p = RunParams(target_fps=args.fps, use_rgb=not args.no_rgb)
    p.keyframes = dataclasses.replace(p.keyframes, n_keyframes=args.keyframes, start_s=args.start, end_s=args.end,
                                      spacing=args.spacing)
    run_dir = run_stray(args.recording, args.out, empty_scene=args.empty_scene, params=p,
                        argv=["dt", "scan-fuse", *sys.argv[2:]])
    log = json.loads((run_dir / "run_log.json").read_text(encoding="utf-8"))
    return 0 if log["status"] in ("pass", "warn") else 1


def _cmd_scan_fit(args) -> int:
    from .bodyscan.fit import FitParams
    from .bodyscan.pipeline import run_fit
    out = run_fit(args.run, params=FitParams(groups=args.groups, iters=args.iters, device=args.device),
                  argv=["dt", "scan-fit", *sys.argv[2:]])
    print((out / "measurements.json").read_text(encoding="utf-8"))
    return 0


def _cmd_scan_run(args) -> int:
    from .bodyscan.ensemble import reported_measurements, run_ensemble
    rep = run_ensemble(args.recording, args.out, k=args.k, workers=args.workers,
                       argv=["dt", "scan-run", *sys.argv[2:]])
    print(json.dumps(reported_measurements(rep), indent=2))
    try:  # avatar colours and texture for the viewer, as the web runner makes them (display only)
        from .bodyscan.display import make_display
        from .bodyscan.texture import bake_texture
        make_display(rep)
        bake_texture(rep, progress=print)
        from .bodyscan.standard_pose import make_standard_display
        make_standard_display(rep)
    except Exception as e:  # noqa: BLE001
        print(f"avatar colours/texture not made ({type(e).__name__}: {e}); the viewer makes them on first open")
    print(f"shown body / ensemble.json: {rep}")
    return 0


def _cmd_scan_measure(args) -> int:
    from .bodyscan.pipeline import measure_fit
    print(json.dumps(measure_fit(args.fit), indent=2))
    return 0


def _cmd_scan_report(args) -> int:
    from .bodyscan.report import write_report
    try:
        out = write_report(args.fit, bcm_path=args.bcm, bcm_date=args.bcm_date, subject_id=args.subject,
                           scan_date=args.scan_date, out=args.out)
    except ValueError as e:
        print(f"scan-report: {e}", file=sys.stderr)
        return 2
    print(out / "report.html")
    return 0


def _cmd_scan_validate(args) -> int:
    from pathlib import Path

    from .bodyscan.validate import read_sheet, run_validation
    try:
        sheet = read_sheet(Path(args.sheet).read_text(encoding="utf-8-sig"))
    except ValueError as e:
        print(f"scan-validate: {e}", file=sys.stderr)
        return 2
    run_validation(sheet, args.out, base=args.base, title=args.title, conditions=args.conditions)
    print(Path(args.out) / "validation_report.md")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dt")
    sub = p.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("serve", help="run the local upload web app (http://127.0.0.1:8000)")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--data-dir", default=None, help="upload storage (default data/real/uploads, git-ignored)")
    w.set_defaults(fn=_cmd_serve)

    iu = sub.add_parser("inspect-upload", help="describe a finalized upload's files (generic; no format assumed)")
    iu.add_argument("upload", help="data/real/uploads/<upload_id>")
    iu.add_argument("--json", help="write the inventory to this file instead of printing it")
    iu.set_defaults(fn=_cmd_inspect_upload)

    sf = sub.add_parser("scan-fuse", help="plan 2026-12-07 stages 2-5: keyframes, segmentation, partial clouds, "
                                          "ICP + pose-graph fusion of an unpacked Stray Scanner recording")
    sf.add_argument("recording", help="unpacked Stray Scanner folder (depth/, confidence/, odometry.csv, rgb.mp4)")
    sf.add_argument("--out", default="results/bodyscan", help="output root (git-ignored)")
    sf.add_argument("--empty-scene", help="optional unpacked Stray folder of the empty scene, same rig")
    sf.add_argument("--keyframes", type=int, default=36)
    sf.add_argument("--start", type=float, help="turn window start, seconds from the first frame")
    sf.add_argument("--end", type=float, help="turn window end, seconds from the first frame")
    sf.add_argument("--fps", type=float, default=10.0, help="frames loaded per second before keyframe selection")
    sf.add_argument("--no-rgb", action="store_true", help="skip RGB (no sharpness, colours or texture features)")
    sf.add_argument("--spacing", choices=["angle", "time"], default="angle", help="keyframe spacing (default angle)")
    sf.set_defaults(fn=_cmd_scan_fuse)

    srun = sub.add_parser("scan-run", help="stages 2-7 K times (keyframe sets shifted by 1/K bin), median + spread")
    srun.add_argument("recording", help="unpacked Stray Scanner folder (only read)")
    srun.add_argument("--out", required=True, help="output folder, e.g. results/bodyscan/<rec> (git-ignored)")
    srun.add_argument("--k", type=int, default=3, help="number of keyframe sets (members)")
    srun.add_argument("--workers", type=int, default=None, help="parallel processes (default k)")
    srun.set_defaults(fn=_cmd_scan_run)

    sfit = sub.add_parser("scan-fit", help="plan 2026-12-07 stages 6-7: fit Anny to a scan-fuse run, slice girths")
    sfit.add_argument("run", help="a scan-fuse run folder (results/bodyscan/<rec>/run_<UTC>)")
    sfit.add_argument("--groups", type=int, default=9, help="keyframe groups with their own arm pose / sway")
    sfit.add_argument("--iters", type=int, default=500)
    sfit.add_argument("--device", default="cpu", help="torch device (cpu or cuda)")
    sfit.set_defaults(fn=_cmd_scan_fit)

    sme = sub.add_parser("scan-measure", help="stage 7 again on a saved scan-fit folder (girth definitions changed)")
    sme.add_argument("fit", help="a fit folder (.../run_<UTC>/fit_<UTC>)")
    sme.set_defaults(fn=_cmd_scan_measure)

    srp = sub.add_parser("scan-report", help="plan 2026-12-07 stage 8: scan girths + Tanita BCM reading in one report")
    srp.add_argument("fit", help="a fit folder (.../run_<UTC>/fit_<UTC>)")
    srp.add_argument("--bcm", help="BCM export (CSV/TSV, columns matched by name) or one reading as JSON")
    srp.add_argument("--bcm-date", help="YYYY-MM-DD: which reading, when the file holds several")
    srp.add_argument("--scan-date", help="YYYY-MM-DD the scan was captured (checks pairing with the BCM reading)")
    srp.add_argument("--subject", help="pseudonymous subject ID (never a name)")
    srp.add_argument("--out", help="output folder (default <fit>/report_<UTC>)")
    srp.set_defaults(fn=_cmd_scan_report)

    sva = sub.add_parser("scan-validate", help="plan 2026-12-07: scan girths vs tape, repeatability over repeat scans")
    sva.add_argument("sheet", help="CSV: subject,scan,fit_dir,waist_1,waist_2,hip_1,...,height_mm (see bodyscan/validate.py)")
    sva.add_argument("--out", required=True)
    sva.add_argument("--base", default=".", help="folder that relative fit_dir paths start from")
    sva.add_argument("--title", default="Body scan validation")
    sva.add_argument("--conditions", default="conditions not recorded", help="clothing, pose, distance, backdrop ...")
    sva.set_defaults(fn=_cmd_scan_validate)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
