"""Command line interface `katarak`.

Perintah: train, evaluate, predict, audit, make-splits, bias-report, compare.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import Config


def _cmd_train(args: argparse.Namespace) -> None:
    from .train import train

    cfg = Config.from_yaml(args.config)
    if args.data_root:
        cfg.data.root = args.data_root
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.eval_test:
        cfg.evaluation.report_test = True
    train(cfg, n_jobs=args.jobs, use_cache=not args.no_cache)


def _cmd_evaluate(args: argparse.Namespace) -> None:
    from .inference import CataractClassifier
    from .metrics import format_metrics

    model = CataractClassifier.load(args.model)
    metrics, preds = model.evaluate_directory(args.data, n_jobs=args.jobs)
    print(f"Evaluasi {args.model} pada {args.data}")
    print(format_metrics(metrics))
    if args.output:
        preds.to_csv(args.output, index=False)
        print(f"Prediksi per gambar: {args.output}")


def _cmd_predict(args: argparse.Namespace) -> None:
    from .inference import CataractClassifier, collect_images

    model = CataractClassifier.load(args.model)
    paths = collect_images(args.images)
    if not paths:
        sys.exit("Tidak ada gambar ditemukan.")
    preds = model.predict_paths(paths)
    pos = f"prob_{model.class_names[1]}"
    if args.json:
        cols = ["path", "predicted_name", pos, "confidence"]
        print(json.dumps(preds[cols].to_dict(orient="records"), indent=2))
    else:
        for _, r in preds.iterrows():
            print(f"{r['predicted_name'].upper():<10} {pos}={r[pos]:.3f}  {r['path']}")
    print("\nCatatan: bukan alat diagnosis medis.", file=sys.stderr)


def _cmd_audit(args: argparse.Namespace) -> None:
    from .audit import run_audit

    cfg = Config.from_yaml(args.config)
    if args.data_root:
        cfg.data.root = args.data_root
    run_audit(cfg, args.output_dir)


def _cmd_make_splits(args: argparse.Namespace) -> None:
    from .splits import make_splits, manifest_from_directory, manifest_from_metadata

    cfg = Config.from_yaml(args.config)
    root = args.data_root or cfg.data.root
    if args.from_metadata:
        df = manifest_from_metadata(args.from_metadata, args.metadata_root, cfg.data.classes)
    else:
        dirs = [d for d in (cfg.data.train_dir, cfg.data.valid_dir, cfg.data.test_dir) if d]
        df = manifest_from_directory(root, dirs, cfg.data.classes)
    manifest, summary = make_splits(df, args.test_size, args.val_size, args.seed or cfg.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Manifest: {out}  ({summary['n_output']} gambar, "
          f"{summary['n_duplicates_removed']} duplikat dibuang, "
          f"grup bocor antar split: {summary['groups_in_multiple_splits']})")
    print(json.dumps(summary["split_sizes"]))


def _cmd_bias(args: argparse.Namespace) -> None:
    from .bias import bias_report

    bias_report(args.experiments, args.metadata, args.output_dir)


def _cmd_compare(args: argparse.Namespace) -> None:
    from .compare import compare_report

    compare_report(args.experiment, args.output_dir, args.models, args.metadata,
                   quick=args.quick, n_boot=args.n_boot)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="katarak", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Latih model dari config YAML")
    p.add_argument("--config", "-c", required=True, type=Path)
    p.add_argument("--data-root", help="Override data.root di config")
    p.add_argument("--output-dir", help="Override output_dir di config")
    p.add_argument("--jobs", "-j", type=int, default=-1, help="Jumlah proses ekstraksi fitur")
    p.add_argument("--no-cache", action="store_true", help="Jangan pakai cache fitur")
    p.add_argument("--eval-test", action="store_true",
                   help="Evaluasi test set terkunci (HANYA untuk evaluasi akhir)")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("evaluate", help="Evaluasi model di folder berlabel (<kelas>/*.jpg)")
    p.add_argument("--model", "-m", required=True, type=Path)
    p.add_argument("--data", "-d", required=True, type=Path)
    p.add_argument("--output", "-o", type=Path, help="Simpan prediksi per gambar (CSV)")
    p.add_argument("--jobs", "-j", type=int, default=-1)
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("predict", help="Prediksi satu/lebih gambar atau folder")
    p.add_argument("--model", "-m", required=True, type=Path)
    p.add_argument("images", nargs="+")
    p.add_argument("--json", action="store_true", help="Output JSON")
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("audit", help="Audit dataset: duplikat, leakage, bias sumber data")
    p.add_argument("--config", "-c", required=True, type=Path)
    p.add_argument("--data-root")
    p.add_argument("--output-dir", type=Path)
    p.set_defaults(func=_cmd_audit)

    p = sub.add_parser("make-splits",
                       help="Dataset bersih v2: dedup, split per pasien, test terkunci")
    p.add_argument("--config", "-c", required=True, type=Path,
                   help="Config sumber (folder train/valid lama)")
    p.add_argument("--data-root")
    p.add_argument("--output", "-o", default="data/splits/v2.csv")
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--seed", type=int)
    p.add_argument("--from-metadata",
                   help="Pakai image_metadata.csv hasil audit (tanpa baca gambar)")
    p.add_argument("--metadata-root", help="Root path di metadata (default: 3 segmen terakhir)")
    p.set_defaults(func=_cmd_make_splits)

    p = sub.add_parser("bias-report",
                       help="Evaluasi terkontrol bias (dedup, per pasien, satu/lintas sumber)")
    p.add_argument("experiments", nargs="+", help="Folder eksperimen (artifacts/<nama>)")
    p.add_argument("--metadata", help="artifacts/audit/image_metadata.csv (untuk dedup MD5)")
    p.add_argument("--output-dir", default="artifacts/bias")
    p.set_defaults(func=_cmd_bias)

    p = sub.add_parser("compare",
                       help="Bandingkan + tuning model (nested CV per pasien, test terkunci)")
    p.add_argument("experiment", help="Folder eksperimen berisi features_*.csv")
    p.add_argument("--models", nargs="+", help="Subset kandidat (default: semua)")
    p.add_argument("--metadata", help="image_metadata.csv (untuk dedup MD5)")
    p.add_argument("--output-dir", help="Default: <experiment>/compare")
    p.add_argument("--quick", action="store_true", help="Grid & fold lebih kecil (uji cepat)")
    p.add_argument("--n-boot", type=int, default=1000, help="Jumlah resample bootstrap")
    p.set_defaults(func=_cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
