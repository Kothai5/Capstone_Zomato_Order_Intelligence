"""Task 15: Global and local SHAP explanations for XGBoost."""
import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from sklearn.base import clone
from src.cancel_cross_validation import build_candidate_models


def run_cancel_explainability(X_train, y_train, X_test, freq_counts,
                              best_model_name, final_cancel_pipeline):
    if best_model_name == 'XGBoost':
        pipeline = final_cancel_pipeline
    else:
        pipeline = clone(build_candidate_models(freq_counts, y_train)['XGBoost'])
        pipeline.fit(X_train, y_train)

    model = pipeline.named_steps['model']
    transformed = pipeline[:-1].transform(X_test)
    if hasattr(transformed, 'toarray'):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)
    names = pipeline.named_steps['preprocessor'].get_feature_names_out()
    assert transformed.shape == (len(X_test), len(names))
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    margins = model.predict(transformed, output_margin=True)
    np.testing.assert_allclose(expit(margins), probabilities, atol=1e-6, rtol=0)

    explainer = shap.TreeExplainer(model, model_output='raw')
    values = np.asarray(explainer.shap_values(transformed))
    assert values.shape == transformed.shape, f'Unexpected SHAP shape: {values.shape}'
    base = float(np.asarray(explainer.expected_value).item())
    global_table = pd.DataFrame({'Feature': names,
                                 'Mean Absolute SHAP': np.abs(values).mean(axis=0)})
    global_table = global_table.sort_values('Mean Absolute SHAP', ascending=False).head(5).reset_index(drop=True)

    order = np.argsort(probabilities, kind='stable')
    assert len(order) >= 3
    selected = [('Highest risk', order[-1]), ('Median risk', order[len(order)//2]), ('Lowest risk', order[0])]
    summaries, contributions, explanations = [], [], []
    for label, pos in selected:
        row = values[pos]
        reconstructed = base + float(row.sum(dtype=np.float64))
        error = abs(reconstructed - float(margins[pos]))
        assert error <= 1e-4, f'SHAP additivity failed for {label}: {error}'
        summaries.append({'Risk Group': label, 'Test Row Position': int(pos),
                          'Cancellation Probability': float(probabilities[pos]),
                          'Base Value': base, 'Sum of SHAP Values': float(row.sum(dtype=np.float64)),
                          'Reconstructed Margin': reconstructed, 'Raw Model Margin': float(margins[pos]),
                          'Absolute Error': error, 'Verification': 'Passed'})
        top = np.argsort(-np.abs(row), kind='stable')[:3]
        phrases = []
        for j in top:
            value = float(row[j])
            direction = 'Increases risk' if value > 0 else 'Decreases risk' if value < 0 else 'No change'
            contributions.append({'Risk Group': label, 'Feature': names[j],
                                  'Preprocessed Value': float(transformed[pos, j]),
                                  'Signed SHAP': value, 'Direction': direction})
            feature = str(names[j]).removeprefix('num__').removeprefix('cat__').replace('_', ' ')
            effect = 'raises' if value > 0 else 'lowers' if value < 0 else 'does not change'
            phrases.append(f'{feature} {effect} the estimated risk')
        explanations.append(f'- **{label} (test row position {pos}):** XGBoost estimates a {probabilities[pos]:.2%} cancellation probability; ' + '; '.join(phrases) + '.')
    local_table = pd.DataFrame(summaries)
    contribution_table = pd.DataFrame(contributions)
    explanation_text = '\n'.join(explanations)
    print('\nTask 15 - Global SHAP importance')
    print(global_table.to_markdown(index=False, floatfmt='.6f'))
    print('\nLocal SHAP additivity verification')
    print(local_table.to_markdown(index=False, floatfmt='.8f'))
    print('\nTop three signed contributions per order')
    print(contribution_table.to_markdown(index=False, floatfmt='.6f'))
    print(explanation_text)
    return {'shap_global_table': global_table, 'shap_local_table': local_table,
            'shap_contribution_table': contribution_table, 'shap_explanations': explanation_text}
