
    # PART B Stage 1 Delivery Time ETA

    ## 1. Stage 1 

    Business Brief: "Show customers the expected time taken to deliver the items to them"
    Target = 'delivery_time_min'
    Problem_type = " This is regression problem as the target 'delivery_time_min' is a continuous variable"
    SuccessMetrics = "RMSE in minutes"

    KNN Regressor :- we have used 5 fold cross varlidation and have performed a exhaustive grid search for various values of K between 1 to 31. The best K value among them is K -9 achieving a cross validation rmse of 5.8854 and a validation RMSE of 5.8454. The KNN model has achieved 57.36% increment than the baseline RMSE of 14.3093. But its still higher than the linear regressions values 4.9561. The final decision will be taken after compairing all the models.

    Linear Regression - Coefficient analysists
     Feature                    Coefficient           Absolute_Coefficient
    cat__weather_heavy_rain     13.938611             13.938611
    num__distance_km            10.150752             10.150752
    cat__weather_rain           5.797241              5.797241

    AS per the above table the co efficient analysis statest that in case of heavy rain the time taken to deliver the item increases by 13.93 minutes. A one standard deviaiton increase of the distance will increase the delivery time by 10.15 minutes. Incase of rain , increase of the delivery time byw 5.79 minutes. Thus, the adverse weather and distance are the varibales that impact the delivery time.


######Ridge, Lasso and ElasticNet ##########
    Model      Best_Params                           CV_RMSE     CV_RMSE_STD     Validation_RMSE     Improvement_Percentage
    Ridge      {'model__alpha': 0.774263682681127}    4.974256     0.116544         4.956057               65.364784
    Lasso      {'model__alpha': 0.003593813663804626} 4.973803     0.116125         4.954530               65.375454
    ElasticNet {'model__alpha': 0.003593813663804626, 4.973987     0.116612         4.954765               65.373812
                'model__l1_ratio': 0.9} 

The Ridge , Lasso and ElasticNet regression was applied on the existing pipeline and preporcessed data. Grid search cv was used for parameter tunning with CV fold = 5. Lograthmic values were used ranging from 0.0001 to 1000 was evaluvated and elastic net l1 ratio ranging from 0.1 to 0.9. AS shown in the above that table so far when compared with linear and KNN regressors, Lasso regression performs well with an imporvement percentage of 65.37%. However, this is similar to the linear regression ( simplest model). 

Lasso feature Selection:
Lasso Regression is well know for feature selection. It generally reduces the model complexity by removing redudant variables or removing lesser important features. In this example the lasso has eliminated the feature cat_city_mumbai from the total of 16 features.

Total number of transformed features: 16
Number of exactly zero coefficients: 1
Number of retained coefficients: 14
Features eliminated:cat__city_Mumbai    

Also its noted that the higher the alpha values both Lasso and Elastic net are indicating underfitting caused by excessive regularisation.

Random Forest Regressor:
Random forest regression was implemented on the same validation dataset using the same preprocessor and features . Bootstrap sampling and out of bag score were also enabled around 100 cross validation fits happened.

               Model  Validation_RMSE  Validation_R2   OOB_R2
Initial Random Forest         5.354495        0.85995 0.867323
  Tuned Random Forest         5.249275        0.86540 0.871633

  The tuned random forest has achieved 63.32% percent compared to the baseline value.

  The two feature importance methods used were impurity based feature importance and permutation feature importance. In both these methods the first three features are  same and are in the same order . They are the distance_km, distance_rain, preparation _time . rider load feature came in the top 5 list suggesting it could be one of the important features whereas the others like the distance_peak_hour, hour_sin,hour_cos appeared with negative importance which might protray that these features are redundant or they are weak features in this predictions.

  when compared to random foress lasso's validation RMSE was lesser by 0.3.

  XGBoost:

  The XGboost algorithm was also applied on the same dataset , preprocessor and features. But its is seen that so foar XGboost is showing higher improvement percentation compared to all the existing models. The XG boost has the validation RMSE of 4.922 , the percentage has imporved around 65.6% compared to the baseline values.

  The strong performance of the linear-family models suggests that the engineered features already capture much of the predictive relationship between delivery time and the input variables.

  The validation dataset was used for XGBoost early stopping, which means its validation score also reflects selection of the optimal number of boosting rounds.

   The selected XGBoost configuration will be refitted on the full original training dataset using 212 boosting rounds with early stopping disabled. The original test dataset will then be used to evaluate the selected final model and assess whether the required 30% reduction in test RMSE has been achieved.
  Model             Validation_RMSE  Improvement_Percentage
XGBoost             4.922686               65.597994
Lasso               4.954530               65.375454
ElasticNet          4.954765               65.373812
Ridge               4.956057               65.364784
Linear Regression   4.956106               65.364445
Random Forest       5.249275               63.315640
KNN Regression      6.102152               57.355344
Baseline            14.309301              0.000000

Thus, the model that we will be having is XGBOOST.

## Task 6 - Final Model Evaluation

Selected model: XGBoost; validation RMSE: 4.900726 min.
Baseline test RMSE: 14.749624; final test RMSE: 4.994779.
Test MAE: 3.600536; R²: 0.885316.
Improvement: 66.1362%; success: True.
Data SHA-256: `36d96ffe54cd047906ccdbb84b6eac932f3fd67033a5465f75761f3c2a9b60ef`. Experiment records: 13.

Earlier exploratory linear test evaluation occurred before this refactor; test was not fully untouched. Fixed restaurant frequency counts use the full training split as specified, including internal validation/CV feature counts.

## Task 7 - Residual and Segment Analysis

Residual = actual minus predicted; mean -0.0243, population SD 4.9947 minutes.

### City
| city      |   Order_Count |   Residual_Mean |   Residual_STD |   RMSE |
|:----------|--------------:|----------------:|---------------:|-------:|
| Pune      |           473 |         -0.2197 |         5.5395 | 5.5438 |
| Hyderabad |           426 |         -0.1293 |         5.0210 | 5.0226 |
| Bengaluru |           518 |          0.0152 |         4.9006 | 4.9007 |
| Mumbai    |           525 |          0.0025 |         4.8188 | 4.8188 |
| Delhi     |           450 |          0.2038 |         4.6526 | 4.6571 |

### Distance (Short <=3 km; Medium >3 to 7 km; Long >7 km)
| distance_band   |   Order_Count |   Residual_Mean |   Residual_STD |   RMSE |
|:----------------|--------------:|----------------:|---------------:|-------:|
| Short           |           950 |          0.0538 |         3.6943 | 3.6947 |
| Medium          |          1021 |         -0.1149 |         4.2717 | 4.2733 |
| Long            |           330 |          0.1684 |         5.7297 | 5.7321 |

### Missing distance (excluded from bands)
| Segment          |   Order_Count |    RMSE |   Residual_Mean |   Residual_STD |
|:-----------------|--------------:|--------:|----------------:|---------------:|
| Distance Missing |            91 | 13.7559 |         -0.5209 |        13.7460 |

REVIEW REQUIRED: interpret actual residual spread, least reliable segments (including missing distance), business implications and at least two limitations.

## Task 8 - Saved Model Artefact

`models/eta_pipeline.joblib`; size 0.1462 MB; SHA-256 `b27e84fea6f858710db02c75d8ccca08e77bf78e7dc564feede3a73a4cb27f5f`. Same-process reload verified on training samples. Never load untrusted joblib files.

## PART B Stage 1 - Delivery Time (ETA)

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

- Selected Model: XGBoost
- Validation RMSE: 4.900726 minutes
- Baseline Test RMSE: 14.749624 minutes
- Final Test RMSE: 4.994779 minutes
- Test MAE: 3.600536 minutes
- Test R²: 0.885316
- Percentage Improvement: 66.1362%
- Success Criterion Met: True

### Experiment Tracking

- Data SHA-256: `36d96ffe54cd047906ccdbb84b6eac932f3fd67033a5465f75761f3c2a9b60ef`
- Total Experiment Records: 13

### Validation Protocol Limitations

Earlier exploratory linear test evaluation occurred before this
refactor; therefore, the test dataset was not fully untouched.

Fixed restaurant frequency counts use the full training split as
specified, including internal validation and CV feature counts.

## Task 7 - Residual and Segment Analysis

Residual = Actual Delivery Time - Predicted Delivery Time

- Residual Mean: -0.0243 minutes
- Residual Standard Deviation: 4.9947 minutes

### RMSE by City

| city      |   Order_Count |   Residual_Mean |   Residual_STD |   RMSE |
|:----------|--------------:|----------------:|---------------:|-------:|
| Pune      |           473 |         -0.2197 |         5.5395 | 5.5438 |
| Hyderabad |           426 |         -0.1293 |         5.0210 | 5.0226 |
| Bengaluru |           518 |          0.0152 |         4.9006 | 4.9007 |
| Mumbai    |           525 |          0.0025 |         4.8188 | 4.8188 |
| Delhi     |           450 |          0.2038 |         4.6526 | 4.6571 |

### RMSE by Distance Band

Distance band definitions:

- Short: Distance <= 3 km
- Medium: Distance > 3 km and <= 7 km
- Long: Distance > 7 km

| distance_band   |   Order_Count |   Residual_Mean |   Residual_STD |   RMSE |
|:----------------|--------------:|----------------:|---------------:|-------:|
| Short           |           950 |          0.0538 |         3.6943 | 3.6947 |
| Medium          |          1021 |         -0.1149 |         4.2717 | 4.2733 |
| Long            |           330 |          0.1684 |         5.7297 | 5.7321 |

### Missing Distance Analysis

Orders with missing distance are excluded from the distance bands
and evaluated separately.

| Segment          |   Order_Count |    RMSE |   Residual_Mean |   Residual_STD |
|:-----------------|--------------:|--------:|----------------:|---------------:|
| Distance Missing |            91 | 13.7559 |         -0.5209 |        13.7460 |

### Business Interpretation and Limitations

REVIEW REQUIRED: Interpret the actual residual spread, identify
the least reliable segments (including missing distance), explain
the business implications and document at least two limitations.

## Task 8 - Saved Model Artefact

- Model Path: `models/eta_pipeline.joblib`
- Model Size: 0.1462 MB
- Model SHA-256: `b27e84fea6f858710db02c75d8ccca08e77bf78e7dc564feede3a73a4cb27f5f`
- Model Verification: Same-process reload verified on training samples.

Security Warning: Never load untrusted joblib files.

