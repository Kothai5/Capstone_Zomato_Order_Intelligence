
"""Generate reviewable metrics; preserve earlier report sections."""

def write_report(path, r):

    marker = "## PART B Stage 1 - Delivery Time (ETA)"

    s = r["segments"]

    text = f"""{marker}

## Task 1 - Problem Framing

### Business Description

Business Brief: Show customers the expected time taken to deliver their orders.

The objective is to provide reliable delivery-time estimates to customers,
improve customer satisfaction and manage delivery expectations.

### Machine Learning Problem

- Target Variable: delivery_time_min
- Problem Type: Supervised Regression
- Reason: This is a regression problem because the target variable
  delivery_time_min is a continuous numerical variable.
- Success Metric: Root Mean Squared Error (RMSE) in minutes.
- Baseline: Predict the training-set mean delivery time for every order.
- Success Criterion: The final model must reduce test RMSE by at least
  30% compared to the baseline.

## Task 6 - Final Model Evaluation

### Model Performance

- Selected Model: {r['winning_name']}
- Validation RMSE: {r['winning_val_rmse']:.6f} minutes
- Baseline Test RMSE: {r['baseline_test_rmse']:.6f} minutes
- Final Test RMSE: {r['final_test_rmse']:.6f} minutes
- Test MAE: {r['final_test_mae']:.6f} minutes
- Test R²: {r['final_test_r2']:.6f}
- Percentage Improvement: {r['final_improvement']:.4f}%
- Success Criterion Met: {r['success_criterion_met']}

### Experiment Tracking

- Data SHA-256: `{r['data_version']}`
- Total Experiment Records: {len(r['experiment_log_df'])}

### Validation Protocol Limitations

Earlier exploratory linear test evaluation occurred before this
refactor; therefore, the test dataset was not fully untouched.

Fixed restaurant frequency counts use the full training split as
specified, including internal validation and CV feature counts.

## Task 7 - Residual and Segment Analysis

Residual = Actual Delivery Time - Predicted Delivery Time

- Residual Mean: {s['residual_mean']:.4f} minutes
- Residual Standard Deviation: {s['residual_std']:.4f} minutes

### RMSE by City

{s['city'].to_markdown(index=False, floatfmt='.4f')}

### RMSE by Distance Band

Distance band definitions:

- Short: Distance <= 3 km
- Medium: Distance > 3 km and <= 7 km
- Long: Distance > 7 km

{s['distance'].to_markdown(index=False, floatfmt='.4f')}

### Missing Distance Analysis

Orders with missing distance are excluded from the distance bands
and evaluated separately.

{s['missing'].to_markdown(index=False, floatfmt='.4f')}

### Business Interpretation and Limitations

REVIEW REQUIRED: Interpret the actual residual spread, identify
the least reliable segments (including missing distance), explain
the business implications and document at least two limitations.

## Task 8 - Saved Model Artefact

- Model Path: `models/eta_pipeline.joblib`
- Model Size: {r['model_size_bytes']/1e6:.4f} MB
- Model SHA-256: `{r['model_sha256']}`
- Model Verification: Same-process reload verified on training samples.

Security Warning: Never load untrusted joblib files.

"""

    # Create the report directory if it does not exist
    path.parent.mkdir(parents=True, exist_ok=True)

    # Read the existing report
    old = path.read_text(encoding="utf-8") if path.exists() else ""

    # Preserve content before the marker
    existing_content = old.split(marker, 1)[0].rstrip()

    # Write the updated report
    path.write_text(
        existing_content + "\n\n" + text,
        encoding="utf-8"
    )

    print("ETA report saved successfully:", path)
