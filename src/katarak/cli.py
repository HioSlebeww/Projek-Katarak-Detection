"""Command line interface `katarak`.

Perintah: train, evaluate, predict, audit, make-splits, bias-report, compare,
cnn-train, cnn-evaluate, cnn-protocols, gradcam (Fase 3, butuh `pip install -e ".[deep]"`),
rim-audit, serve, benchmark (Fase 4, butuh `pip install -e ".[serve]"`),
export-onnx (demo statis di browser, butuh `pip install -e ".[export]"`).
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


def _cmd_rim_audit(args: argparse.Namespace) -> None:
    from .audit import rim_audit

    s = rim_audit(args.manifest, args.data_root, args.output_dir, tuple(args.splits),
                  args.threshold)
    print(json.dumps({k: s[k] for k in ("n", "notch_rate_by_class", "label_auc_all",
                                        "label_auc_within_odir")}, indent=2))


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


def _deep_cfg(args: argparse.Namespace) -> Config:
    cfg = Config.from_yaml(args.config)
    if args.data_root:
        cfg.data.root = args.data_root
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if getattr(args, "epochs", None):
        cfg.deep.epochs = args.epochs
    return cfg


def _cmd_cnn_train(args: argparse.Namespace) -> None:
    from .deep.experiment import cnn_train

    cnn_train(_deep_cfg(args), eval_test=args.eval_test)


def _cmd_cnn_evaluate(args: argparse.Namespace) -> None:
    from .deep.experiment import cnn_evaluate

    if args.split == "test" and not args.eval_test:
        raise SystemExit("Test set terkunci: tambahkan --eval-test untuk evaluasi akhir.")
    cnn_evaluate(args.model, args.split, args.data_root, args.output_dir)


def _cmd_cnn_protocols(args: argparse.Namespace) -> None:
    from .deep.experiment import cnn_protocols

    cnn_protocols(_deep_cfg(args), args.protocols, folds=args.folds)


def _cmd_gradcam(args: argparse.Namespace) -> None:
    from .deep.experiment import gradcam_report

    if args.split == "test" and not args.eval_test:
        raise SystemExit("Test set terkunci: tambahkan --eval-test untuk Grad-CAM di test.")
    gradcam_report(args.model, args.split, args.data_root, args.output_dir, args.n_per_group)


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .serving.api import create_app

    app = create_app(model_path=args.model, with_ui=not args.no_ui)
    if args.preload:
        app.state.get_predictor()
    # Di balik proxy HTTPS (HF Spaces, preview) Gradio perlu X-Forwarded-Proto agar URL-nya https.
    uvicorn.run(app, host=args.host, port=args.port, log_level="info",
                proxy_headers=True, forwarded_allow_ips="*")


def _cmd_benchmark(args: argparse.Namespace) -> None:
    from .benchmark import run_benchmark

    res = run_benchmark(args.cnn, args.glcm, args.image, args.n, args.threads, args.output)
    print(json.dumps(res, indent=2))


def _cmd_export_onnx(args: argparse.Namespace) -> None:
    from .deep.export import export_onnx
    from .serving.model_store import resolve_model

    meta = export_onnx(resolve_model(args.model), args.output, opset=args.opset)
    print(json.dumps({k: meta[k] for k in ("experiment", "onnx_bytes", "onnx_sha256", "parity")},
                     indent=2))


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

    p = sub.add_parser("rim-audit",
                       help="Fase 3: prevalensi notch di tepi masker fundus per sumber × kelas")
    p.add_argument("--manifest", "-m", default="data/splits/v2.csv")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", "-o", default="artifacts/audit/rim")
    p.add_argument("--splits", nargs="+", default=["train", "valid"],
                   choices=["train", "valid"], help="Test set tidak diizinkan (terkunci)")
    p.add_argument("--threshold", type=float, default=0.05)
    p.set_defaults(func=_cmd_rim_audit)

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

    def deep_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", "-c", required=True, type=Path)
        p.add_argument("--data-root", help="Override data.root di config")
        p.add_argument("--output-dir", help="Override output_dir di config")
        p.add_argument("--epochs", type=int, help="Override deep.epochs (mis. uji cepat)")

    p = sub.add_parser("cnn-train", help="Fase 3: fine-tune CNN (split manifest, test terkunci)")
    deep_common(p)
    p.add_argument("--eval-test", action="store_true",
                   help="Evaluasi test set terkunci (HANYA untuk evaluasi akhir)")
    p.set_defaults(func=_cmd_cnn_train)

    p = sub.add_parser("cnn-evaluate",
                       help="Fase 3: evaluasi model.pt tersimpan (tanpa latih ulang)")
    p.add_argument("--model", "-m", required=True, type=Path, help="artifacts/<exp>/model.pt")
    p.add_argument("--split", default="valid", choices=["valid", "test"])
    p.add_argument("--data-root")
    p.add_argument("--output-dir", help="Default: folder model.pt")
    p.add_argument("--eval-test", action="store_true", help="Izinkan split test (sekali saja)")
    p.set_defaults(func=_cmd_cnn_evaluate)

    p = sub.add_parser("cnn-protocols",
                       help="Fase 3: protokol bias C/D/E untuk CNN (train+valid saja)")
    deep_common(p)
    p.add_argument("--protocols", nargs="+", default=["C", "D", "E"], choices=list("CDEcde"))
    p.add_argument("--folds", type=int, default=5, help="Jumlah fold protokol C")
    p.set_defaults(func=_cmd_cnn_protocols)

    p = sub.add_parser("gradcam", help="Fase 3: Grad-CAM + metrik perhatian di luar retina")
    p.add_argument("--model", "-m", required=True, type=Path, help="artifacts/<exp>/model.pt")
    p.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    p.add_argument("--data-root")
    p.add_argument("--output-dir")
    p.add_argument("--n-per-group", type=int, default=2, help="Contoh per sumber×kelas di galeri")
    p.add_argument("--eval-test", action="store_true", help="Izinkan split test")
    p.set_defaults(func=_cmd_gradcam)

    p = sub.add_parser("serve", help="Fase 4: REST API + demo web (butuh `.[serve]`)")
    p.add_argument("--model", "-m", help="model.pt (default: env KATARAK_MODEL_PATH/URL)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-ui", action="store_true", help="Hanya API, tanpa demo Gradio")
    p.add_argument("--preload", action="store_true", help="Muat model saat start")
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("benchmark", help="Fase 4: latensi inferensi CPU (GLCM vs CNN)")
    p.add_argument("--cnn", help="model.pt")
    p.add_argument("--glcm", help="model.joblib")
    p.add_argument("--image", help="Gambar uji (default: fundus sintetis 1024 px)")
    p.add_argument("-n", type=int, default=30, help="Jumlah pengulangan")
    p.add_argument("--threads", type=int, help="torch.set_num_threads")
    p.add_argument("--output", "-o", help="Simpan JSON")
    p.set_defaults(func=_cmd_benchmark)

    p = sub.add_parser("export-onnx", help="Ekspor CNN + Grad-CAM ke ONNX untuk demo di browser")
    p.add_argument("--model", "-m", help="model.pt (default: KATARAK_MODEL_* / artifacts)")
    p.add_argument("--output", "-o", default="web/model", help="Folder output (model.onnx/json)")
    p.add_argument("--opset", type=int, default=18)
    p.set_defaults(func=_cmd_export_onnx)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
