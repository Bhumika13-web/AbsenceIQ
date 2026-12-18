"""Describe an HR file WITHOUT printing any of its rows.

Run this on the machine that holds the data:
    python tools/inspect_file.py path/to/file.csv

It prints: column names, how the importer would match them, and - only for columns that
look like leave type / attendance code / approval / department - the list of distinct
values with counts (codes such as CL, SL, PL, never names or IDs). It then does a dry run
of the import and prints totals. Read the output before sharing it with anyone.
Use --all-codes to also list other columns that have 25 or fewer distinct values.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import importer  # noqa: E402

SAFE_FIELDS = ["leave_category", "attendance_status", "approval_status", "department"]
NEVER_LIST = ["employee_id", "employee_name"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    parser.add_argument("--all-codes", action="store_true")
    args = parser.parse_args()
    path = Path(args.file)
    raw = importer.read_table(path.read_bytes(), path.name)
    mapping = importer.guess_mapping(raw.columns)
    layout = importer.guess_layout(mapping)
    print(f"File: {path.name}\nRows: {len(raw):,}   Columns: {len(raw.columns)}\n")
    print("COLUMN NAMES (exactly as in the file):")
    for column in raw.columns:
        filled = int((raw[column].astype(str).str.strip() != "").sum())
        print(f"  - {column!r:40} filled in {filled:,} rows, {raw[column].nunique():,} distinct values")
    print(f"\nDETECTED LAYOUT: {layout}")
    print("AUTO-MATCHED FIELDS:")
    for field, column in mapping.items():
        print(f"  {importer.FIELD_LABELS[field]:32} <- {column!r}")
    unmatched = [f for f in importer.FIELDS if f not in mapping]
    print("NOT MATCHED:", ", ".join(importer.FIELD_LABELS[f] for f in unmatched) or "none")

    print("\nCODES / VALUE LISTS (no names or IDs):")
    listed = set()
    for field in SAFE_FIELDS:
        if field in mapping:
            column = mapping[field]
            listed.add(column)
            counts = raw[column].astype(str).str.strip().value_counts()
            print(f"\n  {column!r} ({importer.FIELD_LABELS[field]}), {len(counts)} distinct:")
            for value, n in counts.head(60).items():
                suggestion = ""
                if field == "leave_category":
                    suggestion = f"  -> {importer.suggest_category(value)}"
                elif field == "attendance_status":
                    suggestion = f"  -> {importer.suggest_status(value)}"
                print(f"     {value!r:32} {n:>8,}{suggestion}")
    if args.all_codes:
        skip = listed | {mapping.get(f) for f in NEVER_LIST}
        for column in raw.columns:
            if column in skip or raw[column].nunique() > 25:
                continue
            print(f"\n  {column!r}: " + ", ".join(f"{v!r} ({n})" for v, n in
                                                raw[column].astype(str).str.strip().value_counts().items()))
    for field in ("date", "leave_start_date", "leave_end_date"):
        if field in mapping:
            dates = importer.to_dates(raw[mapping[field]])
            print(f"\nDATE RANGE in {mapping[field]!r}: {dates.min():%d %b %Y} to {dates.max():%d %b %Y} "
                  f"({int(dates.isna().sum())} unreadable)")
    if layout in importer.REQUIRED and all(f in mapping for f in importer.REQUIRED[layout]):
        try:
            register, report = importer.build_register(raw, mapping, layout)
            print(f"\nDRY RUN OK: {report.rows_out:,} daily records, {report.employees:,} employees.")
            for line in report.notes + report.warnings:
                print("  *", line)
        except Exception as error:   # report the problem, never the data
            print(f"\nDRY RUN FAILED: {error}")
    else:
        print("\nDRY RUN SKIPPED: required columns were not matched. Send the column names above and the "
              "importer's matching can be adjusted.")


if __name__ == "__main__":
    main()
