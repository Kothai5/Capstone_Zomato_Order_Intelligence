"""Task 16: persist and verify the final cancellation pipeline."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted
from src.features import build_features


def save_cancel_artifacts(final_cancel_pipeline, X_test, model_path,
                          threshold_path, best_threshold, best_model_name):
    model_path = Path(model_path)
    threshold_path = Path(threshold_path)
    check_is_fitted(final_cancel_pipeline)
    steps = list(final_cancel_pipeline.named_steps)
    assert steps[0] == "features", "Feature engineering must be first"
    assert final_cancel_pipeline.named_steps["features"].func is build_features
    assert "preprocessor" in steps and steps[-1] == "model"
    assert np.array_equal(final_cancel_pipeline.classes_, [0, 1])

    assert threshold_path.is_file(), "Threshold JSON is missing"
    with threshold_path.open(encoding="utf-8") as file:
        config = json.load(file)
    threshold = float(config["threshold"])
    assert 0.05 <= threshold <= 0.95
    assert np.isclose(threshold, best_threshold, rtol=0, atol=1e-12)
    assert config["model"] == best_model_name

    model_path.parent.mkdir(parents=True, exist_ok=True)
    original_probabilities = final_cancel_pipeline.predict_proba(X_test)[:, 1]
    joblib.dump(final_cancel_pipeline, model_path)
    assert model_path.is_file()
    size_bytes = model_path.stat().st_size
    size_mb = size_bytes / 1_000_000
    assert 0 < size_bytes < 25_000_000, "Model must be below 25 MB"

    loaded_pipeline = joblib.load(model_path)
    loaded_probabilities = loaded_pipeline.predict_proba(X_test)[:, 1]
    np.testing.assert_allclose(original_probabilities, loaded_probabilities,
                               rtol=0, atol=1e-12)
    np.testing.assert_array_equal(original_probabilities >= threshold,
                                  loaded_probabilities >= threshold)
    max_difference = float(np.max(np.abs(original_probabilities - loaded_probabilities)))
    artifact_table = pd.DataFrame([
        {"Artefact": "models/cancel_pipeline.joblib", "Size (MB)": size_mb, "Verification": "Passed"},
        {"Artefact": "models/cancel_threshold.json", "Size (MB)": threshold_path.stat().st_size / 1_000_000, "Verification": "Passed"},
    ])
    verification_table = pd.DataFrame({
        "Check": ["Fitted pipeline", "build_features first", "Model below 25 MB",
                  "Threshold and model name match", "Reloaded probabilities match",
                  "Threshold-based predictions match"],
        "Result": ["Passed"] * 6,
    })
    print("\nTask 16 - Final Artefact Verification")
    print(artifact_table.to_markdown(index=False, floatfmt=".6f"))
    print(verification_table.to_markdown(index=False))
    print(f"Maximum probability difference: {max_difference:.12g}")
    return {"cancel_artifact_table": artifact_table,
            "cancel_artifact_verification": verification_table,
            "cancel_model_size_mb": size_mb,
            "cancel_reload_max_difference": max_difference,
            "cancel_saved_threshold": threshold,
            "cancel_pipeline_steps": " -> ".join(steps)}
