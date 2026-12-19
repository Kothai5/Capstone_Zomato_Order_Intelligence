import pandas as pd 
import numpy as np

from scipy.stats import (
    shapiro,
    ttest_ind,
    mannwhitneyu,
    f_oneway,
    kruskal,
    chi2_contingency
)

def exploratory_analysis(df,df_order):
    #To find the skewness between delivery_time_min and order_value_inr.
    columns_to_check = ['delivery_time_min','order_value_inr']
    skewness_result =[]

    for columns in columns_to_check:
            orginal_skewness = df[columns].skew()

            #Apply log transform
            if (df[columns] <=0 ).any():
                  raise ValueError(f"{columns} containing negative values. Hence cannot apply log transofrmation")
            log_skewness = np.log1p(df[columns]).skew()

            skewness_result.append({
                  "Feature": columns,
                  "skewness_before": orginal_skewness,
                  "skewness_after": log_skewness
            })
    skewness_table = pd.DataFrame(skewness_result)
    # Top 3 features that correlate with delivery time 
    exclude_columns = ['delivery_time_min','order_id','restaurant_id','customer_id']
    target = 'delivery_time_min'
    #Select only numeric values
    numeric_df = df.select_dtypes(include=np.number)

    candidate_features =numeric_df.drop(columns = exclude_columns, errors = 'ignore')

    correlations = candidate_features.corrwith(df[target])

    correlations = correlations.dropna()

    top_features = correlations.reindex(
        correlations.abs().sort_values(
            ascending=False
        ).head(3).index
    )

    correlation_table = pd.DataFrame({
        "Feature": top_features.index,
        "Correlation with Delivery Time": top_features.values
    })

    #Data quality assessment
        # ==================================================
    # DATA QUALITY ASSESSMENT
    # ==================================================

    data_quality = []

    # --------------------------------------------------
    # 1. Accuracy
    # --------------------------------------------------

    items = pd.to_numeric(
        df_order["items"], errors="coerce"
    )

    distance = pd.to_numeric(
        df_order["distance_km"], errors="coerce"
    )

    impossible_items = items == 0
    impossible_distance = distance < 0

    accuracy_mask = (
        impossible_items | impossible_distance
    )

    accuracy_count = int(accuracy_mask.sum())

    data_quality.append({
        "Dimension": "Accuracy",
        "Affected Rows": accuracy_count,
        "Data Defect": "Zero items or negative distances",
        "Cleaning Step": "Step 4 - Remove impossible values"
    })

    # --------------------------------------------------
    # 2. Completeness
    # --------------------------------------------------

    missing_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather"
    ]

    missing_mask = (
        df_order[missing_columns]
        .isna()
        .any(axis=1)
    )

    text_na_mask = (
        df_order["weather"]
        .astype("string")
        .str.strip()
        .str.upper()
        .eq("NA")
        .fillna(False)
    )

    completeness_mask = missing_mask | text_na_mask

    completeness_count = int(completeness_mask.sum())

    data_quality.append({
        "Dimension": "Completeness",
        "Affected Rows": completeness_count,
        "Data Defect": (
            "Missing distance, preparation time, "
            "rider load or weather, including text NA"
        ),
        "Cleaning Step": (
            "Step 2 - Standardisation; "
            "Task 4 - Imputation"
        )
    })

    # --------------------------------------------------
    # 3. Consistency
    # --------------------------------------------------

    # Identify inconsistent city names

    city_text = df_order["city"].astype("string")

    standard_city = (
        city_text.str.strip()
        .str.title()
        .replace("Bangalore", "Bengaluru")
    )

    inconsistent_city = (
        city_text.ne(standard_city).fillna(False)
    )

    # Identify day-first timestamps.
    # Year-first is treated as the standard format.

    timestamp_text = (
        df_order["order_ts"]
        .astype("string")
        .str.strip()
    )

    year_first_mask = timestamp_text.str.match(
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$",
        na=False
    )

    day_first_mask = timestamp_text.str.match(
        r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$",
        na=False
    )

    # Parse each timestamp format separately

    parsed_year_first = pd.to_datetime(
        timestamp_text.where(year_first_mask),
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    parsed_day_first = pd.to_datetime(
        timestamp_text.where(day_first_mask),
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    parsed_dates = parsed_year_first.fillna(
        parsed_day_first
    )

    inconsistent_dates = (
        day_first_mask | parsed_dates.isna()
    )

    # Identify currency formatting defects

    inconsistent_order_values = (
        df_order["order_value_inr"]
        .astype("string")
        .str.contains(
            r"INR|,",
            case=False,
            regex=True,
            na=False
        )
    )

    consistency_mask = (
        inconsistent_city |
        inconsistent_dates |
        inconsistent_order_values
    )

    consistency_count = int(consistency_mask.sum())

    data_quality.append({
        "Dimension": "Consistency",
        "Affected Rows": consistency_count,
        "Data Defect": (
            "Inconsistent city names, timestamp "
            "formats and currency formatting"
        ),
        "Cleaning Step": (
            "Step 2 - Standardise strings; "
            "Step 3 - Correct data types"
        )
    })

    # --------------------------------------------------
    # 4. Timeliness
    # --------------------------------------------------

    start_date = pd.Timestamp("2026-01-01 00:00")
    end_date = pd.Timestamp("2026-04-30 23:59")

    outside_window = (
        parsed_dates.notna() &
        (
            (parsed_dates < start_date) |
            (parsed_dates > end_date) |
            (parsed_dates > pd.Timestamp.now())
        )
    )

    timeliness_count = int(outside_window.sum())

    data_quality.append({
        "Dimension": "Timeliness",
        "Affected Rows": timeliness_count,
        "Data Defect": (
            "None found"
            if timeliness_count == 0
            else "Timestamps outside permitted date window"
        ),
        "Cleaning Step": (
            "Task 3 - Timestamp validation"
        )
    })

    # --------------------------------------------------
    # Create final data quality table
    # --------------------------------------------------

    quality_table = pd.DataFrame(data_quality)

    assert len(quality_table) == 4

    assert quality_table["Affected Rows"].between(
        0, len(df_order)
    ).all()

    print("\nDATA QUALITY ASSESSMENT")
    print("Raw rows assessed:", len(df_order))
    print("Zero item rows:", impossible_items.sum())
    print("Negative distance rows:", impossible_distance.sum())
    print("Accuracy affected rows:", accuracy_count)
    print("Completeness affected rows:", completeness_count)
    print("Inconsistent city rows:", inconsistent_city.sum())
    print("Day-first timestamp rows:", day_first_mask.sum())
    print("Currency formatting rows:", inconsistent_order_values.sum())
    print("Unparsed timestamps:", parsed_dates.isna().sum())
    print("Consistency affected rows:", consistency_count)
    print("Timeliness affected rows:", timeliness_count)

    print(quality_table.to_string(index=False))

    # --------------------------------------------------
    # 4. Generate Markdown report
    # --------------------------------------------------
    from pathlib import Path
    BASE_PATH = Path(__file__).resolve().parent.parent
    report_path = Path(BASE_PATH/"reports")
    report_path.mkdir(parents=True, exist_ok=True)

    markdown = f"""
# Task 7 – Exploratory Data Analysis

## 1. Skewness Analysis

{skewness_table.to_markdown(index=False, floatfmt=".4f")}

## 2. Top Three Features Correlated with Delivery Time

{correlation_table.to_markdown(index=False, floatfmt=".4f")}

## 3. Data Quality Assessment

{quality_table.to_markdown(index=False)}

"""

    output_file = report_path / "partA_eda.md"

    output_file.write_text(markdown, encoding="utf-8")

    print(f"EDA report saved to: {output_file}")

    print("Checking return objects:", flush=True)
    print(type(skewness_table), flush=True)
    print(type(correlation_table), flush=True)
    print(type(quality_table), flush=True)
    print("Returning from exploratory_analysis now...", flush=True)
    return skewness_table, correlation_table, quality_table

def run_hypothesis_tests(train):
    alpha = 0.05
    # ==================================================
    # TEST 1: Clear weather vs Rain weather
    # ==================================================

    clear = (
        train.loc[train["weather"] == "clear", "delivery_time_min"]
        .dropna()
    )

    rain = (
        train.loc[train["weather"] == "rain", "delivery_time_min"]
        .dropna()
    )

    # Take a random sample of exactly 500 from each group
    if len(clear) < 500 or len(rain) < 500:
        raise ValueError(
            "Clear and Rain groups must each contain at least 500 rows."
        )

    clear_sample = clear.sample(n=500, random_state=42)
    rain_sample = rain.sample(n=500, random_state=42)

    # Shapiro-Wilk normality tests
    clear_shapiro = shapiro(clear_sample)
    rain_shapiro = shapiro(rain_sample)

    clear_is_normal = clear_shapiro.pvalue > alpha
    rain_is_normal = rain_shapiro.pvalue > alpha

    print("\nTEST 1: NORMALITY CHECK")
    print("Clear Shapiro statistic:", clear_shapiro.statistic)
    print("Clear Shapiro p-value:", clear_shapiro.pvalue)
    print("Rain Shapiro statistic:", rain_shapiro.statistic)
    print("Rain Shapiro p-value:", rain_shapiro.pvalue)

    # Compare the two weather groups
    if clear_is_normal and rain_is_normal:

        test1 = ttest_ind(
            clear_sample,
            rain_sample,
            equal_var=False
        )

        test1_name = "Independent two-sample t-test (Welch)"

    else:

        test1 = mannwhitneyu(
            clear_sample,
            rain_sample,
            alternative="two-sided"
        )

        test1_name = "Mann-Whitney U test"

    print("\nTEST 1: WEATHER COMPARISON")
    print("Test used:", test1_name)
    print("Test statistic:", test1.statistic)
    print("P-value:", test1.pvalue)

    if test1.pvalue < alpha:
        print(
            "Decision: Reject H0. There is statistically significant "
            "evidence of a difference between Clear and Rain delivery times."
        )
    else:
        print(
            "Decision: Fail to reject H0. There is insufficient evidence "
            "of a difference between Clear and Rain delivery times."
        )

    print(
        "H0: Delivery times are the same for Clear and Rain weather."
    )
    print(
        "H1: Delivery times differ between Clear and Rain weather."
    )

    # ==================================================
    # TEST 2: Compare delivery time across five cities
    # ==================================================

    city_groups = [
        group["delivery_time_min"].dropna().to_numpy()
        for _, group in train.groupby("city")
    ]

    city_names = sorted(train["city"].dropna().unique())

    if len(city_groups) != 5:
        raise ValueError(
            f"Expected five cities, but found {len(city_groups)}."
        )

    # Follow the assignment's normality-based test selection
    if clear_is_normal and rain_is_normal:

        test2 = f_oneway(*city_groups)
        test2_name = "One-way ANOVA"

    else:

        test2 = kruskal(*city_groups)
        test2_name = "Kruskal-Wallis test"

    print("\nTEST 2: CITY COMPARISON")
    print("Cities:", city_names)
    print("Test used:", test2_name)
    print("Test statistic:", test2.statistic)
    print("P-value:", test2.pvalue)

    if test2.pvalue < alpha:
        print(
            "Decision: Reject H0. At least one city has a statistically "
            "different delivery-time distribution."
        )
    else:
        print(
            "Decision: Fail to reject H0. There is insufficient evidence "
            "of a difference across cities."
        )

    print(
        "H0: Delivery times are equal across all five cities."
    )
    print(
        "H1: At least one city differs."
    )

    # ==================================================
    # TEST 3: Payment mode vs cancellation
    # ==================================================

    contingency_table = pd.crosstab(
        train["payment_mode"],
        train["cancelled"]
    )

    chi2, p_value, degrees_freedom, expected = chi2_contingency(
        contingency_table
    )

    expected_table = pd.DataFrame(
        expected,
        index=contingency_table.index,
        columns=contingency_table.columns
    )

    print("\nTEST 3: CHI-SQUARE TEST")
    print("Observed frequencies:")
    print(contingency_table)

    print("\nExpected frequencies:")
    print(expected_table)

    print("\nChi-square statistic:", chi2)
    print("Degrees of freedom:", degrees_freedom)
    print("P-value:", p_value)

    if p_value < alpha:
        print(
            "Decision: Reject H0. Payment mode and cancellation "
            "are statistically associated."
        )
    else:
        print(
            "Decision: Fail to reject H0. There is insufficient evidence "
            "of an association between payment mode and cancellation."
        )

    print(
        "H0: Payment mode and cancellation are independent."
    )
    print(
        "H1: Payment mode and cancellation are associated."
    )

    # ==================================================
    # TEST 4: 95% confidence interval for mean delivery time
    # ==================================================

    delivery = train["delivery_time_min"].dropna()

    n = len(delivery)
    mean_delivery = delivery.mean()
    std_delivery = delivery.std(ddof=1)

    margin_of_error = 1.96 * std_delivery / np.sqrt(n)

    lower_ci = mean_delivery - margin_of_error
    upper_ci = mean_delivery + margin_of_error

    print("\nTEST 4: 95% CONFIDENCE INTERVAL")
    print("Number of training orders:", n)
    print("Mean delivery time:", mean_delivery)
    print("Lower confidence limit:", lower_ci)
    print("Upper confidence limit:", upper_ci)

    print(
        f"We are 95% confident that the population mean delivery time "
        f"lies between {lower_ci:.2f} and {upper_ci:.2f} minutes."
    )

    # ==================================================
    # TYPE I AND TYPE II ERRORS FOR TEST 1
    # ==================================================

    print("\nTYPE I AND TYPE II ERRORS — TEST 1")
    print(
        "Type I error: Concluding that Clear and Rain delivery times "
        "differ when, in reality, they do not."
    )
    print(
        "Type II error: Concluding that there is insufficient evidence "
        "of a difference when a real difference exists."
    )
        # ==================================================
    # GENERATE TASK 8 MARKDOWN REPORT
    # ==================================================

    from pathlib import Path

    BASE_PATH = Path(__file__).resolve().parent.parent

    report_path = BASE_PATH / "reports" / "partA_eda.md"

    # --------------------------------------------------
    # Normality test results
    # --------------------------------------------------

    normality_table = pd.DataFrame([
        {
            "Weather": "Clear",
            "Sample Size": len(clear_sample),
            "Shapiro Statistic": clear_shapiro.statistic,
            "P-value": clear_shapiro.pvalue,
            "Decision": (
                "Fail to reject H0"
                if clear_is_normal
                else "Reject H0"
            )
        },
        {
            "Weather": "Rain",
            "Sample Size": len(rain_sample),
            "Shapiro Statistic": rain_shapiro.statistic,
            "P-value": rain_shapiro.pvalue,
            "Decision": (
                "Fail to reject H0"
                if rain_is_normal
                else "Reject H0"
            )
        }
    ])

    # --------------------------------------------------
    # Dynamic hypothesis test decisions
    # --------------------------------------------------

    weather_decision = (
        "Reject H0"
        if test1.pvalue < alpha
        else "Fail to reject H0"
    )

    city_decision = (
        "Reject H0"
        if test2.pvalue < alpha
        else "Fail to reject H0"
    )

    chi_square_decision = (
        "Reject H0"
        if p_value < alpha
        else "Fail to reject H0"
    )

    # --------------------------------------------------
    # Test selection and hypotheses
    # --------------------------------------------------

    if clear_is_normal and rain_is_normal:

        test_justification = (
            "Neither normality test rejects normality. "
            "Welch's independent two-sample t-test "
            "was selected for the weather comparison."
        )

        weather_h0 = (
            "Mean delivery times are equal for "
            "clear and rain weather."
        )

        weather_h1 = (
            "Mean delivery times differ between "
            "clear and rain weather."
        )

        city_h0 = (
            "Mean delivery times are equal "
            "across all five cities."
        )

        city_h1 = (
            "At least one city has a different "
            "mean delivery time."
        )

        city_justification = (
            "One-way ANOVA was selected following "
            "the assignment's normality-based protocol."
        )

    else:

        test_justification = (
            "At least one Shapiro-Wilk test rejects "
            "normality at the 5% significance level. "
            "The non-parametric Mann-Whitney U test "
            "was therefore selected."
        )

        weather_h0 = (
            "Delivery-time distributions are equal "
            "for clear and rain weather."
        )

        weather_h1 = (
            "Delivery-time distributions differ "
            "between clear and rain weather."
        )

        city_h0 = (
            "Delivery-time distributions are equal "
            "across all five cities."
        )

        city_h1 = (
            "At least one city has a different "
            "delivery-time distribution."
        )

        city_justification = (
            "Kruskal-Wallis was selected following "
            "the assignment's normality-based protocol."
        )

    # --------------------------------------------------
    # Business interpretations
    # --------------------------------------------------

    weather_interpretation = (
        "Delivery times differ significantly between "
        "clear and rainy weather, supporting the use "
        "of weather information in ETA estimation."
        if test1.pvalue < alpha
        else
        "There is insufficient statistical evidence "
        "of a delivery-time difference between "
        "clear and rainy weather."
    )

    city_interpretation = (
        "At least one city has significantly different "
        "delivery times, suggesting that city-specific "
        "operational differences should be investigated."
        if test2.pvalue < alpha
        else
        "There is insufficient statistical evidence "
        "of delivery-time differences across the "
        "five cities."
    )

    payment_interpretation = (
        "Payment mode and cancellation are statistically "
        "associated, suggesting that payment information "
        "may be useful for cancellation-risk analysis."
        if p_value < alpha
        else
        "There is insufficient statistical evidence "
        "of an association between payment mode "
        "and cancellation."
    )

    # --------------------------------------------------
    # Summary table
    # --------------------------------------------------

    hypothesis_table = pd.DataFrame([
        {
            "Test": test1_name,
            "Statistic": test1.statistic,
            "P-value": test1.pvalue,
            "Significance Level": alpha,
            "Decision": weather_decision
        },
        {
            "Test": test2_name,
            "Statistic": test2.statistic,
            "P-value": test2.pvalue,
            "Significance Level": alpha,
            "Decision": city_decision
        },
        {
            "Test": "Chi-square test of independence",
            "Statistic": chi2,
            "P-value": p_value,
            "Significance Level": alpha,
            "Decision": chi_square_decision
        }
    ])

    # --------------------------------------------------
    # Confidence interval table
    # --------------------------------------------------

    confidence_table = pd.DataFrame([
        ["Number of training orders", n],
        ["Mean delivery time", mean_delivery],
        ["Sample standard deviation", std_delivery],
        ["Margin of error", margin_of_error],
        ["Confidence level (%)", 95],
        ["Lower confidence limit", lower_ci],
        ["Upper confidence limit", upper_ci]
    ], columns=["Metric", "Value"])

    # --------------------------------------------------
    # Build Markdown content
    # --------------------------------------------------

    hypothesis_markdown = f"""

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
- Significance level: {alpha}.

{normality_table.to_markdown(index=False, floatfmt=".6g")}

### Test Selection

{test_justification}

### Hypotheses

- H0: {weather_h0}
- H1: {weather_h1}

| Parameter | Result |
|---|---|
| Selected test | {test1_name} |
| Test statistic | {test1.statistic:.6f} |
| P-value | {test1.pvalue:.6e} |
| Significance level | {alpha} |
| Decision | {weather_decision} |

**Business interpretation:** {weather_interpretation}

## 2. City Comparison

{city_justification}

### Hypotheses

- H0: {city_h0}
- H1: {city_h1}

| Parameter | Result |
|---|---|
| Selected test | {test2_name} |
| Test statistic | {test2.statistic:.6f} |
| P-value | {test2.pvalue:.6e} |
| Significance level | {alpha} |
| Decision | {city_decision} |

**Business interpretation:** {city_interpretation}

## 3. Payment Mode and Cancellation

### Hypotheses

- H0: Payment mode and cancellation are independent.
- H1: Payment mode and cancellation are associated.

### Observed Frequencies

{contingency_table.to_markdown()}

### Expected Frequencies

{expected_table.to_markdown(floatfmt=".4f")}

### Test Results

| Parameter | Result |
|---|---|
| Chi-square statistic | {chi2:.6f} |
| Degrees of freedom | {degrees_freedom} |
| P-value | {p_value:.6e} |
| Significance level | {alpha} |
| Decision | {chi_square_decision} |

**Business interpretation:** {payment_interpretation}

A statistically significant association does not
establish causation because other factors may
influence both payment mode and cancellation.

## 4. 95% Confidence Interval

Formula:

Mean +/- 1.96 * (sample standard deviation / sqrt(n))

{confidence_table.to_markdown(index=False, floatfmt=".6f")}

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

{hypothesis_table.to_markdown(index=False, floatfmt=".6g")}

"""

    # --------------------------------------------------
    # Append Task 8 without duplicating previous results
    # --------------------------------------------------

    if report_path.exists():

        existing_content = report_path.read_text(
            encoding="utf-8"
        )

        # Remove previously generated Task 8 content
        # before writing the latest results.

        existing_content = existing_content.split(
            "# Task 8 - Hypothesis Testing"
        )[0].rstrip()

    else:

        existing_content = ""

    report_path.write_text(
        existing_content + "\n\n" + hypothesis_markdown,
        encoding="utf-8"
    )

    print(
        f"Hypothesis testing report saved to: {report_path}"
    )
    return {
        "weather_test": test1,
        "city_test": test2,
        "chi_square": {
            "statistic": chi2,
            "p_value": p_value,
            "observed": contingency_table,
            "expected": expected_table
        },
        "confidence_interval": (lower_ci, upper_ci)
    }

