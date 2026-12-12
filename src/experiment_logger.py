"""Experiment logging helpers."""
import json
import numpy as np
import pandas as pd

class ExperimentLogger:
    def __init__(self, data_version):
        self.data_version = data_version
        self.records = []

    def log_experiment(
        self,
        run_id,
        model,
        params,
        cv_rmse_mean=None,
        cv_rmse_std=None,
        val_rmse=None,
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes=""
    ):

        self.records.append({
            "run_id": run_id,
            "model": model,
            "data_version": self.data_version,
            "params_json": json.dumps(_json_safe(params), allow_nan=False),
            "cv_rmse_mean": cv_rmse_mean,
            "cv_rmse_std": cv_rmse_std,
            "val_rmse": val_rmse,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "test_r2": test_r2,
            "notes": notes
        })

    def save(self, path, final=False):
        df = pd.DataFrame(self.records)
        mask = df.run_id.eq("FINAL")
        metrics = ["test_rmse", "test_mae", "test_r2"]
        assert len(df) >= (13 if final else 12)
        assert df.run_id.is_unique and mask.sum() == int(final)
        assert df.data_version.eq(self.data_version).all() and len(self.data_version) == 64
        assert df.val_rmse.notna().all()
        assert df.loc[~mask, metrics].isna().all().all()
        assert df.loc[mask, metrics].notna().all().all()
        assert df.params_json.map(lambda x: isinstance(json.loads(x), dict)).all()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return df

def _json_safe(x):
    if isinstance(x, np.generic):
        return _json_safe(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None  # e.g. XGBoost missing=np.nan; JSON null represents this sentinel
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x
