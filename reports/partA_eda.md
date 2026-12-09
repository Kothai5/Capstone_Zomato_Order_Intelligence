
# Task 7 – Exploratory Data Analysis

## 1. Skewness Analysis

| Feature           |   skewness_before | skewness_after                                        |
|:------------------|------------------:|:------------------------------------------------------|
| delivery_time_min |            0.7173 | 0       4.177459                                      |
|                   |                   | 1       4.079231                                      |
|                   |                   | 2       4.185099                                      |
|                   |                   | 3       3.683867                                      |
|                   |                   | 4       3.720862                                      |
|                   |                   |           ...                                         |
|                   |                   | 9563    3.927896                                      |
|                   |                   | 9564    4.127134                                      |
|                   |                   | 9565    3.828641                                      |
|                   |                   | 9566    4.352855                                      |
|                   |                   | 9567    4.112512                                      |
|                   |                   | Name: delivery_time_min, Length: 9568, dtype: float64 |
| order_value_inr   |           10.5778 | 0       6.692084                                      |
|                   |                   | 1       7.290975                                      |
|                   |                   | 2       6.267201                                      |
|                   |                   | 3       6.263398                                      |
|                   |                   | 4       5.961005                                      |
|                   |                   |           ...                                         |
|                   |                   | 9563    5.497168                                      |
|                   |                   | 9564    6.637258                                      |
|                   |                   | 9565    6.028279                                      |
|                   |                   | 9566    6.846943                                      |
|                   |                   | 9567    7.171657                                      |
|                   |                   | Name: order_value_inr, Length: 9568, dtype: float64   |

## 2. Top Three Features Correlated with Delivery Time

| Feature       |   Correlation with Delivery Time |
|:--------------|---------------------------------:|
| distance_km   |                           0.7820 |
| prep_time_min |                           0.3703 |
| avg_prep_min  |                           0.3310 |

## 3. Data Quality Assessment

| Dimension    |   Affected_Rows | Data_Defect                          | Cleaning_step                          |   Affected Rows | Data Defect                                  | Cleaning Step                                         |
|:-------------|----------------:|:-------------------------------------|:---------------------------------------|----------------:|:---------------------------------------------|:------------------------------------------------------|
| Accuracy     |           11932 | Zero or negative items               | Removal of impossible values completed |             nan | nan                                          | nan                                                   |
| Completeness |             246 | Missing values or Text NA in weather | Standardise Strings                    |             nan | nan                                          | nan                                                   |
| Timelessness |           13429 | Inconsistent data types              | Data type completed                    |             nan | nan                                          | nan                                                   |
| Consistency  |             nan | nan                                  | nan                                    |             651 | Timestamps outside the permitted date window | Validated timestamps against the required date window |

