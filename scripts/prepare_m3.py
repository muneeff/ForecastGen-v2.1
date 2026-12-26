from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter
from pathlib import Path


def parse_tsf(path: Path):
    with zipfile.ZipFile(path, "r") as zf:
        tsf_files = [n for n in zf.namelist() if n.lower().endswith(".tsf")]
        if not tsf_files:
            raise FileNotFoundError("No .tsf file found inside the supplied ZIP archive.")
        raw = zf.read(tsf_files[0])
    text = raw.decode("cp1252")
    records = []
    data_started = False
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.lower() == "@data":
            data_started = True
            continue
        if not data_started or line.startswith("#") or line.startswith("@"):
            continue
        parts = line.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"Malformed TSF data record at line {line_no}: {line[:120]}")
        sid, start_timestamp, values_field = parts
        try:
            values = [float(x) for x in values_field.split(",")]
        except ValueError as exc:
            raise ValueError(f"Non-numeric observation in TSF record {sid} (line {line_no}).") from exc
        records.append({"series_id": sid, "start_timestamp": start_timestamp, "values": values})
    if not records:
        raise ValueError("The TSF archive contained no parsed time series.")
    return records, tsf_files[0]


def main():
    ap = argparse.ArgumentParser(description="Prepare the predefined short M3 Monthly cohort with an untouched 18-month outer horizon.")
    ap.add_argument("--archive", required=True, help="Path to m3_monthly_dataset.zip")
    ap.add_argument("--out", required=True, help="Output directory for the derived public cohort")
    ap.add_argument("--horizon", type=int, default=18)
    ap.add_argument("--min-development-length", type=int, default=48)
    ap.add_argument("--max-development-length", type=int, default=62)
    ap.add_argument("--expected-count", type=int, default=342)
    args = ap.parse_args()

    archive = Path(args.archive)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_records, tsf_name = parse_tsf(archive)
    selected, audit = [], []
    for rec in raw_records:
        vals = rec["values"]
        if len(vals) <= args.horizon:
            continue
        dev, outer = vals[:-args.horizon], vals[-args.horizon:]
        keep = args.min_development_length <= len(dev) <= args.max_development_length
        audit.append({
            "series_id": rec["series_id"],
            "total_observations_in_tsf": len(vals),
            "development_length": len(dev),
            "outer_horizon": len(outer),
            "selected_short_cohort": keep,
        })
        if keep:
            selected.append({
                "series_id": rec["series_id"],
                "start_timestamp": rec["start_timestamp"],
                "development": dev,
                "outer_test": outer,
            })

    if len(selected) != args.expected_count:
        raise RuntimeError(
            f"Cohort count mismatch: expected {args.expected_count}, found {len(selected)}. "
            "Do not continue until the source archive and cohort definition are checked."
        )
    if any(len(r["outer_test"]) != args.horizon for r in selected):
        raise RuntimeError("At least one selected series has an invalid outer horizon.")

    cohort_meta = {
        "dataset": "M3 Monthly",
        "source_archive": archive.name,
        "source_tsf_member": tsf_name,
        "n_source_series": len(raw_records),
        "n_selected_series": len(selected),
        "outer_horizon": args.horizon,
        "development_length_range": [args.min_development_length, args.max_development_length],
    }
    cohort_path = out / "m3_monthly_short_cohort.json"
    with open(cohort_path, "w", encoding="utf-8") as f:
        json.dump({**cohort_meta, "series": selected}, f, ensure_ascii=False)

    # Selection-stage file physically excludes the official outer-test values.
    development_only = [
        {"series_id": r["series_id"], "start_timestamp": r["start_timestamp"], "development": r["development"]}
        for r in selected
    ]
    development_path = out / "m3_monthly_short_development.json"
    with open(development_path, "w", encoding="utf-8") as f:
        json.dump({**cohort_meta, "series": development_only}, f, ensure_ascii=False)

    audit_path = out / "m3_monthly_cohort_audit.csv"
    with open(audit_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit[0].keys()))
        writer.writeheader()
        writer.writerows(audit)

    length_counts = Counter(len(r["development"]) for r in selected)
    length_path = out / "cohort_length_distribution.csv"
    with open(length_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["development_length", "series_count"])
        writer.writeheader()
        for length, count in sorted(length_counts.items()):
            writer.writerow({"development_length": length, "series_count": count})

    manifest = {
        "source_archive": archive.name,
        "source_tsf_member": tsf_name,
        "total_series": len(raw_records),
        "selected_series": len(selected),
        "development_length_min": min(len(r["development"]) for r in selected),
        "development_length_max": max(len(r["development"]) for r in selected),
        "outer_horizon": args.horizon,
        "development_length_counts": {str(k): int(v) for k, v in sorted(length_counts.items())},
        "domain_metadata": "not present in the source TSF attributes; no domain subgroup claims should be made from this file alone",
    }
    with open(out / "dataset_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"Source series: {len(raw_records)}")
    print(f"Selected short series: {len(selected)}")
    print(f"Development lengths: {manifest['development_length_min']}..{manifest['development_length_max']}")
    print(f"Outer horizon: {args.horizon}")
    print(f"Saved final cohort: {cohort_path}")
    print(f"Saved development-only cohort (no outer-test values): {development_path}")


if __name__ == "__main__":
    main()
