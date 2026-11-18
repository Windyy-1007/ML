"""Run the complete ViClickbait-2025 data preparation and EDA pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.config import ensure_project_dirs, load_config, set_global_seed
from modules.data import download_file, read_and_audit, save_clean_dataset, write_json
from modules.eda import run_eda
from modules.split import create_stratified_splits, save_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.json")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--skip-eda", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_project_dirs(config)
    set_global_seed(int(config["seed"]))
    raw_path = Path(config["data"]["raw_path"])
    download_manifest = download_file(config["data"]["url"], raw_path, force=args.force_download)
    clean, quality = read_and_audit(raw_path)
    quality["download"] = download_manifest
    write_json(quality, config["data"]["quality_report_path"])
    save_clean_dataset(clean, config["data"]["clean_path"])

    split_df, split_audit = create_stratified_splits(
        clean,
        seed=int(config["seed"]),
        test_size=float(config["split"]["test_size"]),
        validation_size=float(config["split"]["validation_size"]),
    )
    save_splits(split_df, config["data"]["split_indices_path"], ROOT / "data" / "processed")
    write_json(split_audit, ROOT / "reports" / "split_audit.json")

    summary = None
    if not args.skip_eda:
        summary = run_eda(
            clean,
            config["eda"]["figures_dir"],
            config["eda"]["summary_path"],
            config["eda"]["observations_path"],
            top_k=int(config["eda"]["top_k"]),
            example_k=int(config["eda"]["example_k"]),
            quality=quality,
        )

    print(json.dumps({
        "raw_rows": quality["raw_rows"],
        "clean_rows": quality["rows_after_cleaning"],
        "split_counts": split_audit["counts"],
        "leakage_free": split_audit["leakage_free"],
        "eda_generated": summary is not None,
        "raw_path": str(raw_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
