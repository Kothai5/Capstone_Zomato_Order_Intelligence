import json
import math

from pathlib import Path
from datetime import datetime, timezone
from collections import deque
from threading import Lock

import numpy as np


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_PATH = Path(__file__).resolve().parent.parent

LOG_DIR = BASE_PATH / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "predictions.jsonl"


# --------------------------------------------------
# Monitoring Class
# --------------------------------------------------

class PredictionMonitor:

    def __init__(self):

        # Counter metrics
        self.total_predictions = 0
        self.total_errors = 0

        # Gauge: last 100 cancellation flags
        self.recent_cancel_flags = deque(maxlen=100)

        # Latency distribution
        self.latencies = []

        # Thread safety for concurrent API requests
        self.lock = Lock()

    # ----------------------------------------------
    # Record successful prediction
    # ----------------------------------------------

    def record_prediction(
        self,
        endpoint,
        model_version,
        prediction,
        confidence,
        latency_ms,
        cancel_flag=None
    ):

        log_entry = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,

            "confidence": confidence,

            "latency_ms": round(
                float(latency_ms), 6
            )
        }

        # Prevent non-standard JSON values
        if not math.isfinite(float(latency_ms)):
            raise ValueError("Invalid latency")

        with self.lock:

            # Write one JSON object per line
            with open(
                LOG_FILE,
                "a",
                encoding="utf-8"
            ) as f:

                f.write(
                    json.dumps(
                        log_entry,
                        allow_nan=False
                    ) + "\n"
                )

            # Update counter
            self.total_predictions += 1

            # Update latency distribution
            self.latencies.append(
                float(latency_ms)
            )

            # Update cancellation-risk gauge
            if cancel_flag is not None:

                self.recent_cancel_flags.append(
                    int(cancel_flag)
                )

    # ----------------------------------------------
    # Record failed prediction request
    # ----------------------------------------------

    def record_error(
        self,
        endpoint,
        model_version,
        latency_ms,
        error_type
    ):

        log_entry = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": None,
            "confidence": None,

            "latency_ms": round(
                float(latency_ms), 6
            ),

            "error_type": error_type
        }

        with self.lock:

            self.total_errors += 1

            with open(
                LOG_FILE,
                "a",
                encoding="utf-8"
            ) as f:

                f.write(
                    json.dumps(
                        log_entry,
                        allow_nan=False
                    ) + "\n"
                )

    # ----------------------------------------------
    # Calculate monitoring metrics
    # ----------------------------------------------

    def get_metrics(self):

        with self.lock:

            # Gauge calculation
            if self.recent_cancel_flags:

                flagged_share = (
                    sum(self.recent_cancel_flags)
                    / len(self.recent_cancel_flags)
                )

            else:

                flagged_share = None

            # Latency distribution
            if self.latencies:

                latencies = np.asarray(
                    self.latencies,
                    dtype=float
                )

                latency_metrics = {
                    "count": len(latencies),

                    "mean_ms": float(
                        np.mean(latencies)
                    ),

                    "p50_ms": float(
                        np.percentile(latencies, 50)
                    ),

                    "p95_ms": float(
                        np.percentile(latencies, 95)
                    ),

                    "p99_ms": float(
                        np.percentile(latencies, 99)
                    )
                }

            else:

                latency_metrics = {
                    "count": 0,
                    "mean_ms": None,
                    "p50_ms": None,
                    "p95_ms": None,
                    "p99_ms": None
                }

            return {

                "counter": {
                    "total_predictions":
                        self.total_predictions,

                    "total_errors":
                        self.total_errors
                },

                "gauge": {
                    "cancel_flagged_share":
                        flagged_share,

                    "window_size":
                        len(self.recent_cancel_flags)
                },

                "latency_distribution":
                    latency_metrics
            }


# --------------------------------------------------
# Shared monitoring instance
# --------------------------------------------------

monitor = PredictionMonitor()