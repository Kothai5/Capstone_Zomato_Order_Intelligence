import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import monitor, LOG_FILE


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_PATH = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_PATH / "data"

RANDOM_STATE = 42
NUMBER_OF_RECORDS = 100

INPUT_FEATURES = [
    "customer_id",
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "is_value_outlier"
]


# --------------------------------------------------
# Load complete test records
# --------------------------------------------------

test_df = pd.read_csv(DATA_DIR / "test.csv")

complete_rows = test_df.dropna(
    subset=INPUT_FEATURES
)

sample_rows = complete_rows.sample(
    n=NUMBER_OF_RECORDS,
    random_state=RANDOM_STATE,
    replace=False
)

print("=" * 60)
print("ZOMATO API MONITORING VERIFICATION")
print("=" * 60)

print(f"Available complete rows: {len(complete_rows)}")
print(f"Selected test records: {len(sample_rows)}")
print(f"Expected prediction requests: {NUMBER_OF_RECORDS * 2}")


# --------------------------------------------------
# Record initial log file position
# --------------------------------------------------

initial_log_count = 0

if LOG_FILE.exists():

    with open(LOG_FILE, "r", encoding="utf-8") as f:

        initial_log_count = sum(1 for line in f)


# --------------------------------------------------
# Simulation variables
# --------------------------------------------------

eta_requests = 0
cancel_requests = 0

cancel_flags = []

# Client-side end-to-end latency
request_latencies = []


# --------------------------------------------------
# Execute 200 simulated API requests
# --------------------------------------------------

with TestClient(app) as client:

    # A fresh process should have empty metrics
    initial_metrics = monitor.get_metrics()

    assert initial_metrics["counter"][
        "total_predictions"
    ] == 0

    assert initial_metrics["counter"][
        "total_errors"
    ] == 0

    for i, (_, row) in enumerate(
        sample_rows.iterrows(),
        start=1
    ):

        # Convert Pandas record to JSON-safe dictionary
        row_df = row[INPUT_FEATURES].to_frame().T

        payload = json.loads(
            row_df.to_json(orient="records")
        )[0]

        payload["order_ts"] = pd.to_datetime(
            payload["order_ts"]
        ).isoformat()

        # ------------------------------------------
        # ETA prediction request
        # ------------------------------------------

        start = perf_counter()

        eta_response = client.post(
            "/predict/eta",
            json=payload
        )

        request_latencies.append(
            (perf_counter() - start) * 1000
        )

        assert eta_response.status_code == 200

        eta_result = eta_response.json()

        assert np.isfinite(
            eta_result["eta_minutes"]
        )

        assert eta_result["eta_minutes"] > 0

        eta_requests += 1

        # ------------------------------------------
        # Cancellation prediction request
        # ------------------------------------------

        start = perf_counter()

        cancel_response = client.post(
            "/predict/cancel-risk",
            json=payload
        )

        request_latencies.append(
            (perf_counter() - start) * 1000
        )

        assert cancel_response.status_code == 200

        cancel_result = cancel_response.json()

        assert (
            0 <= cancel_result["cancel_probability"] <= 1
        )

        assert cancel_result["flag"] in [0, 1]

        cancel_flags.append(
            cancel_result["flag"]
        )

        cancel_requests += 1

        # Display progress every 10 records
        if i % 10 == 0:

            print(
                f"Completed {i * 2}/200 "
                "prediction requests"
            )

    # ----------------------------------------------
    # Retrieve monitoring metrics
    # ----------------------------------------------

    metrics_response = client.get("/metrics")

    assert metrics_response.status_code == 200

    metrics = metrics_response.json()


# --------------------------------------------------
# Verify counter metrics
# --------------------------------------------------

print("\n" + "=" * 60)
print("COUNTER METRICS")
print("=" * 60)

total_requests = eta_requests + cancel_requests

assert eta_requests == 100
assert cancel_requests == 100
assert total_requests == 200

assert metrics["counter"]["total_predictions"] == 200

assert metrics["counter"]["total_errors"] == 0

print(f"ETA requests: {eta_requests}")
print(f"Cancellation requests: {cancel_requests}")
print(f"Total prediction requests: {total_requests}")

print(
    "Total errors:",
    metrics["counter"]["total_errors"]
)

print("PASS: Counter metrics verified")


# --------------------------------------------------
# Verify gauge metrics
# --------------------------------------------------

print("\n" + "=" * 60)
print("GAUGE METRICS")
print("=" * 60)

expected_flagged_share = np.mean(cancel_flags)

actual_flagged_share = metrics["gauge"][
    "cancel_flagged_share"
]

assert metrics["gauge"]["window_size"] == 100

assert np.isclose(
    expected_flagged_share,
    actual_flagged_share
)

print(f"Cancellation window size: {len(cancel_flags)}")
print(f"Flagged orders: {sum(cancel_flags)}")

print(
    f"Non-flagged orders: "
    f"{len(cancel_flags) - sum(cancel_flags)}"
)

print(
    f"Expected flagged share: "
    f"{expected_flagged_share:.4%}"
)

print(
    f"Actual flagged share: "
    f"{actual_flagged_share:.4%}"
)

print("PASS: Gauge metrics verified")


# --------------------------------------------------
# Verify latency distribution
# --------------------------------------------------

print("\n" + "=" * 60)
print("LATENCY DISTRIBUTION")
print("=" * 60)

latency = metrics["latency_distribution"]

assert latency["count"] == 200

assert (
    0 <= latency["p50_ms"]
    <= latency["p95_ms"]
    <= latency["p99_ms"]
)

print(f"Latency observations: {latency['count']}")

print(f"Mean: {latency['mean_ms']:.4f} ms")
print(f"P50:  {latency['p50_ms']:.4f} ms")
print(f"P95:  {latency['p95_ms']:.4f} ms")
print(f"P99:  {latency['p99_ms']:.4f} ms")

print("PASS: Latency distribution verified")


# --------------------------------------------------
# Client-side end-to-end latency
# --------------------------------------------------

print("\nCLIENT-SIDE END-TO-END LATENCY")

assert len(request_latencies) == 200

for percentile in [50, 95, 99]:

    value = np.percentile(
        request_latencies,
        percentile
    )

    print(f"P{percentile}: {value:.4f} ms")


# --------------------------------------------------
# Read only logs generated by this simulation
# --------------------------------------------------

with open(LOG_FILE, "r", encoding="utf-8") as f:

    all_lines = f.readlines()

new_lines = all_lines[initial_log_count:]

assert len(new_lines) == 200

print("\n" + "=" * 60)
print("STRUCTURED LOG VERIFICATION")
print("=" * 60)

print(f"Existing log entries: {initial_log_count}")
print(f"New log entries: {len(new_lines)}")


# --------------------------------------------------
# Verify log structure and privacy
# --------------------------------------------------

required_keys = {
    "timestamp",
    "model_version",
    "endpoint",
    "prediction",
    "confidence",
    "latency_ms"
}

allowed_prediction_keys = {
    "cancel_probability",
    "flag",
    "threshold"
}

eta_log_count = 0
cancel_log_count = 0

for line in new_lines:

    entry = json.loads(line)

    # Exact allowlist prevents unexpected fields
    assert set(entry.keys()) == required_keys

    assert np.isfinite(entry["latency_ms"])
    assert entry["latency_ms"] >= 0

    if entry["endpoint"] == "/predict/eta":

        eta_log_count += 1

        assert isinstance(
            entry["prediction"],
            (int, float)
        )

        assert entry["prediction"] > 0

        assert entry["confidence"] is None

    elif entry["endpoint"] == "/predict/cancel-risk":

        cancel_log_count += 1

        prediction = entry["prediction"]

        assert set(
            prediction.keys()
        ) == allowed_prediction_keys

        probability = prediction["cancel_probability"]
        flag = prediction["flag"]
        threshold = prediction["threshold"]

        assert 0 <= probability <= 1

        assert flag == int(probability >= threshold)

        expected_confidence = (
            probability
            if flag == 1
            else 1 - probability
        )

        assert np.isclose(
            entry["confidence"],
            expected_confidence
        )

    else:

        raise AssertionError("Unexpected endpoint")

assert eta_log_count == 100
assert cancel_log_count == 100

print(f"ETA log entries: {eta_log_count}")
print(f"Cancellation log entries: {cancel_log_count}")

print("PASS: Exactly one log entry per prediction")
print("PASS: All required JSON fields present")
print("PASS: No unexpected request or identifier fields")


# --------------------------------------------------
# Print 20 sample log entries
# --------------------------------------------------

print("\n" + "=" * 60)
print("20 SAMPLE STRUCTURED LOG ENTRIES")
print("=" * 60)

for line in new_lines[:20]:

    print(line.strip())


# --------------------------------------------------
# Final verification result
# --------------------------------------------------

print("\n" + "=" * 60)
print("ALL MONITORING VERIFICATION TESTS PASSED")
print("=" * 60)