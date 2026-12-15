"""Validate imported raw/cleaned snapshots; does not perform or claim original cleaning."""
import argparse
import csv
import json
from pathlib import Path


def inspect(path, keys, limit=None):
    seen = set()
    duplicate_keys = 0
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames
        if not headers or any(k not in headers for k in keys):
            raise ValueError("Missing schema/key columns: {}".format(path))
        for row in reader:
            if limit is not None and count >= limit:
                break
            count += 1
            if keys:
                key = tuple(row[k] for k in keys)
                if any(v in (None, "", "?") for v in key):
                    raise ValueError("Missing key: {}".format(path))
                duplicate_keys += key in seen
                seen.add(key)
            if "score" in row and row["score"] not in ("", "?"):
                if not 0 <= float(row["score"]) <= 100:
                    raise ValueError("Invalid score: {}".format(path))
            if "sum_click" in row and int(row["sum_click"]) < 0:
                raise ValueError("Negative clicks: {}".format(path))
    if duplicate_keys:
        raise ValueError("Duplicate keys: {} ({})".format(path, duplicate_keys))
    return dict(rows_checked=count, duplicate_keys=duplicate_keys, columns=headers,
                scope="full" if limit is None else "first_{}_rows".format(limit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parents[2] / "dataset")
    parser.add_argument("--full-vle", action="store_true", help="Scan all VLE rows instead of first 1000")
    args = parser.parse_args()
    keys = {
        "studentInfo": ["code_module", "code_presentation", "id_student"],
        "studentRegistration": ["code_module", "code_presentation", "id_student"],
        "studentAssessment": ["id_assessment", "id_student"],
        "assessments": ["id_assessment"], "vle": ["id_site"],
        "courses": ["code_module", "code_presentation"], "studentVle": [],
    }
    report = {"operation": "snapshot_validation_only", "cleaning_script_available": False,
              "note": "Original cleaning was external; this script validates supplied snapshots.",
              "tables": {}}
    for name, key in keys.items():
        limit = 1000 if name == "studentVle" and not args.full_vle else None
        raw = inspect(args.dataset / "raw" / (name + ".csv"), key, limit)
        cleaned = inspect(args.dataset / "cleaned" / (name + ".csv"), key, limit)
        if raw["columns"] != cleaned["columns"] or raw["rows_checked"] != cleaned["rows_checked"]:
            raise ValueError("Snapshot schema/row-count mismatch: {}".format(name))
        report["tables"][name] = {"raw": raw, "cleaned": cleaned}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
