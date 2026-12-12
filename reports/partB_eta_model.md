
    # PART B Stage 1 Delivery Time ETA

    ## 1. Stage 1 

    Business Brief: "Show customers the expected time taken to deliver the items to them"
    Target = 'delivery_time_min'
    Problem_type = " This is regression problem as the target 'delivery_time_min' is a continuous variable"
    SuccessMetrics = "RMSE in minutes"

    KNN Regressor :- we have used 5 fold cross varlidation and have performed a exhaustive grid search for various values of K between 1 to 31. The best K value among them is K - 13 achieving a cross validation rmse of 5.8854 and a validation RMSE of 5.8454. The KNN model has achieved 59% increment than the baseline RMSE of 14.3093. But its still higher than the linear regressions values 4.9798. The final decision will be taken after compairing all the models.

    Linear Regression - Coefficient analysists
     Feature                    Coefficient           Absolute_Coefficient
    cat__weather_heavy_rain     13.938611             13.938611
    num__distance_km            10.150752             10.150752
    cat__weather_rain           5.797241              5.797241

    AS per the above table the co efficient analysis statest that in case of heavy rain the time taken to deliver the item increases by 13.93 minutes. A one standard deviaiton increase of the distance will increase the delivery time by 10.15 minutes. Incase of rain , increase of the delivery time byw 5.79 minutes. Thus, the adverse weather and distance are the varibales that impact the delivery time.