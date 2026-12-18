
import json
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# 1. Project paths and required files
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

CSV_FILES = [
    "orders.csv",
    "customers.csv",
    "restaurants.csv",
    "interactions.csv",
    "tickets.csv",
    "anomaly_truth.csv"
]

JSON_FILES = [
    "golden_set.json",
    "help_center.json"
]


# --------------------------------------------------
# 2. Locate generated data files
# --------------------------------------------------

def locate_file(filename):

    matches = sorted(DATA_DIR.rglob(filename))

    if not matches:

        raise FileNotFoundError(
            f"Required file not found: {filename}"
        )

    if len(matches) > 1:

        raise ValueError(
            f"Multiple copies found for {filename}: "
            f"{matches}"
        )

    return matches[0]


# --------------------------------------------------
# 3. Recursively extract JSON keys
# --------------------------------------------------

def extract_json_keys(data, prefix=""):

    keys = set()

    if isinstance(data, dict):

        for key, value in data.items():

            full_key = (
                f"{prefix}.{key}"
                if prefix else key
            )

            keys.add(full_key)

            keys.update(
                extract_json_keys(value, full_key)
            )

    elif isinstance(data, list):

        for item in data:

            keys.update(
                extract_json_keys(item, prefix)
            )

    return keys


# --------------------------------------------------
# 4. Inspect CSV schemas
# --------------------------------------------------

def inspect_csv_files():

    schema = {}

    for filename in CSV_FILES:

        path = locate_file(filename)

        # Read column headers only.
        # No customer records are printed.

        df = pd.read_csv(path, nrows=0)

        columns = df.columns.tolist()

        schema[filename] = columns

        print(f"\nFile: {filename}")

        print(f"Path: {path.relative_to(ROOT)}")

        print(f"Number of columns: {len(columns)}")

        for index, column in enumerate(columns, 1):

            print(f"  {index}. {column}")

    return schema


# --------------------------------------------------
# 5. Inspect JSON schemas
# --------------------------------------------------

def inspect_json_files():

    schema = {}

    for filename in JSON_FILES:

        path = locate_file(filename)

        with open(path, "r", encoding="utf-8") as file:

            data = json.load(file)

        keys = sorted(extract_json_keys(data))

        schema[filename] = keys

        print(f"\nFile: {filename}")

        print(f"Path: {path.relative_to(ROOT)}")

        print(f"Number of unique key paths: {len(keys)}")

        for index, key in enumerate(keys, 1):

            print(f"  {index}. {key}")

    return schema


# --------------------------------------------------
# 6. Main execution and verification
# --------------------------------------------------

def main():

    print("=" * 70)

    print("TASK 6(ii) - RESPONSIBLE AI: PRIVACY AUDIT")

    print("=" * 70)

    print("\nCSV FILE SCHEMAS")

    csv_schema = inspect_csv_files()

    print("\nJSON FILE SCHEMAS")

    json_schema = inspect_json_files()

    # Verify all required files were inspected

    assert len(csv_schema) == 6

    assert len(json_schema) == 2

    assert all(csv_schema.values())

    assert all(json_schema.values())

    csv_count = sum(
        len(columns)
        for columns in csv_schema.values()
    )

    json_count = sum(
        len(keys)
        for keys in json_schema.values()
    )

    print("\nPRIVACY AUDIT SUMMARY")

    print(f"CSV files inspected: {len(csv_schema)}")

    print(f"JSON files inspected: {len(json_schema)}")

    print(f"Total CSV columns: {csv_count}")

    print(f"Total JSON key paths: {json_count}")

    print(f"Total fields to classify: {csv_count + json_count}")

    print("\nPASS: All eight required files inspected.")

    print("PASS: No customer record values printed.")

    print("\nPRIVACY SCHEMA EXTRACTION COMPLETED")


if __name__ == "__main__":

    main()
