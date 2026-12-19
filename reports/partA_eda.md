
# Task 7 – Exploratory Data Analysis

## 1. Skewness Analysis

| Feature           |   skewness_before |   skewness_after |
|:------------------|------------------:|-----------------:|
| delivery_time_min |            0.7173 |          -0.0730 |
| order_value_inr   |           10.5778 |           0.6741 |

## 2. Top Three Features Correlated with Delivery Time

| Feature       |   Correlation with Delivery Time |
|:--------------|---------------------------------:|
| distance_km   |                           0.7820 |
| prep_time_min |                           0.3703 |
| avg_prep_min  |                           0.3310 |

## 3. Data Quality Assessment

| Dimension    |   Affected Rows | Data Defect                                                                  | Cleaning Step                                             |
|:-------------|----------------:|:-----------------------------------------------------------------------------|:----------------------------------------------------------|
| Accuracy     |              40 | Zero items or negative distances                                             | Step 4 - Remove impossible values                         |
| Completeness |            1432 | Missing distance, preparation time, rider load or weather, including text NA | Step 2 - Standardisation; Task 4 - Imputation             |
| Consistency  |            4574 | Inconsistent city names, timestamp formats and currency formatting           | Step 2 - Standardise strings; Step 3 - Correct data types |
| Timeliness   |               0 | None found                                                                   | Task 3 - Timestamp validation                             |



# Task 8 - Hypothesis Testing

All statistical tests were performed using the
imputed training dataset only.

Significance level: 0.05.

## 1. Weather Comparison

### Shapiro-Wilk Normality Test

- H0: The sample follows a normal distribution.
- H1: The sample does not follow a normal distribution.
- Random sample size: 500 orders per weather group.
- Random seed: 42.
- Significance level: 0.05.

| Weather   |   Sample Size |   Shapiro Statistic |     P-value | Decision   |
|:----------|--------------:|--------------------:|------------:|:-----------|
| Clear     |           500 |            0.965823 | 2.17467e-09 | Reject H0  |
| Rain      |           500 |            0.982344 | 9.23174e-06 | Reject H0  |

### Test Selection

At least one Shapiro-Wilk test rejects normality at the 5% significance level. The non-parametric Mann-Whitney U test was therefore selected.

### Hypotheses

- H0: Delivery-time distributions are equal for clear and rain weather.
- H1: Delivery-time distributions differ between clear and rain weather.

| Parameter | Result |
|---|---|
| Selected test | Mann-Whitney U test |
| Test statistic | 89128.500000 |
| P-value | 3.995956e-15 |
| Significance level | 0.05 |
| Decision | Reject H0 |

**Business interpretation:** Delivery times differ significantly between clear and rainy weather, supporting the use of weather information in ETA estimation.

## 2. City Comparison

Kruskal-Wallis was selected following the assignment's normality-based protocol.

### Hypotheses

- H0: Delivery-time distributions are equal across all five cities.
- H1: At least one city has a different delivery-time distribution.

| Parameter | Result |
|---|---|
| Selected test | Kruskal-Wallis test |
| Test statistic | 2.993592 |
| P-value | 5.588984e-01 |
| Significance level | 0.05 |
| Decision | Fail to reject H0 |

**Business interpretation:** There is insufficient statistical evidence of delivery-time differences across the five cities.

## 3. Payment Mode and Cancellation

### Hypotheses

- H0: Payment mode and cancellation are independent.
- H1: Payment mode and cancellation are associated.

### Observed Frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected Frequencies

| payment_mode   |         0 |        1 |
|:---------------|----------:|---------:|
| card           | 1810.2690 | 126.7310 |
| cod            | 1701.8585 | 119.1415 |
| upi            | 4577.5414 | 320.4586 |
| wallet         |  852.3311 |  59.6689 |

### Test Results

| Parameter | Result |
|---|---|
| Chi-square statistic | 182.224912 |
| Degrees of freedom | 3 |
| P-value | 2.917233e-39 |
| Significance level | 0.05 |
| Decision | Reject H0 |

**Business interpretation:** Payment mode and cancellation are statistically associated, suggesting that payment information may be useful for cancellation-risk analysis.

A statistically significant association does not
establish causation because other factors may
influence both payment mode and cancellation.

## 4. 95% Confidence Interval

Formula:

Mean +/- 1.96 * (sample standard deviation / sqrt(n))

| Metric                    |       Value |
|:--------------------------|------------:|
| Number of training orders | 9568.000000 |
| Mean delivery time        |   53.916607 |
| Sample standard deviation |   14.557477 |
| Margin of error           |    0.291697 |
| Confidence level (%)      |   95.000000 |
| Lower confidence limit    |   53.624911 |
| Upper confidence limit    |   54.208304 |

**Interpretation:** If the sampling and interval
estimation procedure were repeated many times,
approximately 95% of the resulting intervals
would contain the true population mean delivery time.

## 5. Type I and Type II Errors

### Type I Error

Concluding that clear and rainy weather have
different delivery times when no real difference exists.

### Type II Error

Failing to detect a real difference in delivery times
between clear and rainy weather.

## 6. Hypothesis Test Summary

| Test                            |   Statistic |     P-value |   Significance Level | Decision          |
|:--------------------------------|------------:|------------:|---------------------:|:------------------|
| Mann-Whitney U test             | 89128.5     | 3.99596e-15 |                 0.05 | Reject H0         |
| Kruskal-Wallis test             |     2.99359 | 0.558898    |                 0.05 | Fail to reject H0 |
| Chi-square test of independence |   182.225   | 2.91723e-39 |                 0.05 | Reject H0         |

