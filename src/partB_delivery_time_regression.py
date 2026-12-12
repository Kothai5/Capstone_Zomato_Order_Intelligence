import pandas as pd 
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from pathlib import Path
BASE_PATH = Path("C:/Users/kotha/OneDrive/Documents/CapstoneProject/")
report_path = Path("C:/Users/kotha/OneDrive/Documents/CapstoneProject/reports")
report_path.mkdir(parents=True, exist_ok=True)

def delivery_time_model(train,test):  

    markdown = f"""
    # PART B Stage 1 Delivery Time ETA

    ## 1. Stage 1 

    Business Brief: "Show customers the expected time taken to deliver the items to them"
    Target = 'delivery_time_min'
    Problem_type = " This is regression problem as the target 'delivery_time_min' is a continuous variable"
    SuccessMetrics = "RMSE in minutes"

    """

    output_file = report_path / "partB_eta_model.md"
    output_file.write_text(markdown, encoding="utf-8")

    print(f"STAGE 1 ETA report saved to: {output_file}")

    # TASK1 of STAGE 1 
    baseline_mean = train['delivery_time_min'].mean()
    baseline_predict_mean = np.full(test.shape[0],baseline_mean)

    print("The baseline mean from training dataset:",baseline_mean)
    print(baseline_predict_mean.shape)

    baseline_rmse = root_mean_squared_error(test['delivery_time_min'],baseline_predict_mean)
    print("The root mean squared error of the base line:" ,baseline_rmse)

    




train = pd.read_csv(BASE_PATH/"data/train_imputed.csv")
test = pd.read_csv(BASE_PATH/"data/test_imputed.csv")
results = delivery_time_model(train,test)
