import numpy as np
import pandas as pd
from pathlib import Path


def clean_orders(df):
    audit_results = []
    def log_audit (StepName,df):
        rowcount = len(df)
        missingcount = df.isnull().sum().sum()
        audit_results.append({"Cleaning Step": StepName,
                              "Total Rows": rowcount,
                              "Missing count": missingcount})
    #Before the start of the cleaning
    log_audit("Before Cleaning",df)
    
    #To remove duplciate records
    df = df.drop_duplicates(keep ="first")

    #log_audit("Remove duplicates",df)

    #Strip white spaces 
    df.apply(
    lambda col: col.str.strip() if col.dtype == 'object' else col
    )

    #Convert city names title 
    df['city'] = df['city'].str.strip().str.title()

    #Replace Bangalore with Bengaluru
    df['city'] = df['city'].replace("Bangalore","Bengaluru")

    #print(df['weather'].unique())

    df['weather'] = df['weather'].replace('NA',np.nan)



    log_audit("Standarsise strings",df)

    #change datatype of the order_value_inr
    
    df['order_value_inr'] = df['order_value_inr'].str.replace('INR','').str.replace(',','').str.strip().astype(float)

    
    #Change the order_ts timestamp value 
    timestamp_text = df['order_ts'].astype("string").str.strip()
    

    # Updated regexes to support both '-' and '/' separators

    year_string_mask = timestamp_text.str.match(r"^\d{4}[-/]\d{2}[-/]\d{2} \d{2}:\d{2}$", na = False)
    day_string_mask = timestamp_text.str.match(r"^\d{2}[-/]\d{2}[-/]\d{4} \d{2}:\d{2}$", na = False)

    parsed_dates = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    # Parse year-first dates using the first format
    if year_string_mask.any():
        parsed_dates.loc[year_string_mask] = pd.to_datetime(
            timestamp_text.loc[year_string_mask],
            format="mixed",
            errors="raise"
        )

    # Parse day-first dates using the second format
    if day_string_mask.any():
        parsed_dates.loc[day_string_mask] = pd.to_datetime(
            timestamp_text.loc[day_string_mask],
            dayfirst=True,
            format="mixed",
            errors="raise"
        )

    # Check for unexpected date formats
    invalid_mask = ~(year_string_mask | day_string_mask)

    if invalid_mask.any():
        raise ValueError(
            "Unexpected date formats found:\n"
            + timestamp_text.loc[invalid_mask].to_string()
        )
        
    df['order_ts'] = parsed_dates
    log_audit("Datatype Changes completed",df)


    #Remove impossible values
    df= df[df['items'] != 0]
    df = df[
    df['distance_km'].isna() |
    (df['distance_km'] >= 0)
          ]

    log_audit("Removal of impossible values completed",df)

# SAVE AUDIT REPORT# 
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    report_path = (
        PROJECT_ROOT / "reports" / "partA_data_audit.md"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    audit_df = pd.DataFrame(audit_results)

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n## Cleaning Steps Audit\n\n")
        file.write(audit_df.to_markdown(index=False))
        file.write("\n\n")
   
    
    return df

def flag_outliers(train,test):
    q3= np.percentile(train['order_value_inr'],75)
    q1 = np.percentile(train['order_value_inr'],25)
    iqr = q3 -q1
    print(iqr)
    lower_bound = q1 - (1.5 * iqr) 
    upper_bound = q3 + (1.5 * iqr)
    train['is_value_outlier'] = (train['order_value_inr'] < lower_bound) | (train['order_value_inr'] > upper_bound)
    test['is_value_outlier'] = (test['order_value_inr'] < lower_bound) | (test['order_value_inr'] > upper_bound)
    #print(train['is_value_outlier'].value_counts())
    #print(test['is_value_outlier'].value_counts())
    # Report outlier counts
    print("Training outliers:", train["is_value_outlier"].sum())
    print("Testing outliers:", test["is_value_outlier"].sum())

    return train,test

def impute_train_test(train,test):
    train = train.copy()
    test = test.copy()

    # Identify numerical columns
    numeric_columns = train.select_dtypes(
        include="number"
    ).columns.tolist()

    # Calculate medians using training data only
    medians = train[numeric_columns].median()

    # Apply training medians to both datasets
    train[numeric_columns] = train[numeric_columns].fillna(medians)

    test[numeric_columns] = test[numeric_columns].fillna(medians)

    # Calculate weather mode using training data only
    weather_mode = train["weather"].mode()

    assert not weather_mode.empty, "Weather has no available mode in training data"

    weather_value = weather_mode.iloc[0]

    # Apply training weather mode to both datasets
    train["weather"] = train["weather"].fillna(weather_value)

    test["weather"] = test["weather"].fillna(weather_value)

    # Assert zero missing values
    assert train.isnull().sum().sum() == 0, \
        "Missing values remain in training data"

    assert test.isnull().sum().sum() == 0, \
        "Missing values remain in testing data"

    print("Training missing values:", train.isnull().sum().sum())
    print("Testing missing values:", test.isnull().sum().sum())

    return train, test
    