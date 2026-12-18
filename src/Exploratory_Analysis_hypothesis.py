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
            log_skewness = np.log1p(df[columns])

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
    data_quality = []
    #Accuracy
    impossible_items = (pd.to_numeric(df_order['items'],errors = 'coerce') <= 0).sum()
    impossible_distance = (df_order['distance_km'].notna() | pd.to_numeric(df_order['distance_km'] <=0 )).sum()
    affected_rows = int(impossible_items)+int(impossible_distance)
    data_quality.append({
          "Dimension": "Accuracy",
          "Affected_Rows": affected_rows,
          "Data_Defect": "Zero or negative items",
          "Cleaning_step": "Removal of impossible values completed"
                        })      
    

    #completeness
    missing_count = (df_order['weather'].isna().sum().sum())
    text_na_count = (
        df_order["weather"]
        .astype("string")
        .str.strip()
        .str.upper()
        .eq("NA")
        .sum()
    )
    data_quality.append({
        "Dimension": "Completeness",
        "Affected_Rows": int(missing_count+text_na_count),
        "Data_Defect": "Missing values or Text NA in weather",
        "Cleaning_step": "Standardise Strings"
                        })                   

    #timelessness
    timestamp_text = df_order["order_ts"].astype("string").str.strip()

    year_first = timestamp_text.str.match(
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$",
        na=False
    )

    day_first = timestamp_text.str.match(
        r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$",
        na=False
    )

    mixed_date_rows = int((year_first | day_first).sum())

    city_text = df_order["city"].astype("string").str.strip()

    inconsistent_city_rows = int(
        (
            city_text.ne(city_text.str.title()) |
            city_text.str.lower().eq("bangalore")
        ).fillna(False).sum()
    )

    inconsistent_order_value_rows = int((df_order['order_value_inr'].str.contains('INR').any() |
                                        df_order['order_value_inr'].str.contains(',').any()).sum())
          
    
    data_quality.append({
          "Dimension": "Timelessness",
          "Affected_Rows": mixed_date_rows|inconsistent_city_rows+inconsistent_order_value_rows,
          "Data_Defect": "Inconsistent data types ",
          "Cleaning_step": "Data type completed"
                        })  

    #consistency
    #two date formats
    parsed_dates = pd.to_datetime(
        timestamp_text,
        format="mixed",
        dayfirst=False,
        errors="coerce"
    )

    start_date = pd.Timestamp("2026-01-01 00:00")
    end_date = pd.Timestamp("2026-04-30 23:59")

    outside_window = (
        parsed_dates.notna() &
        ~parsed_dates.between(start_date, end_date)
    ).sum()

    data_quality.append({

        "Dimension": "Consistency",
         "Affected Rows": int(outside_window),
        "Data Defect": "Timestamps outside the permitted date window",
               "Cleaning Step": "Validated timestamps against the required date window"
    })

    quality_table = pd.DataFrame(data_quality)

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

