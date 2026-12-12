import pandas as pd
import numpy as np
from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler,
    OneHotEncoder
)
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error,r2_score,root_mean_squared_error
from pathlib import Path
BASE_PATH = Path("C:/Users/kotha/OneDrive/Documents/CapstoneProject/")
df_restuarant = pd.read_csv(BASE_PATH/"data/raw/restaurants.csv")

train = pd.read_csv(BASE_PATH/"data/train_imputed.csv")
test = pd.read_csv(BASE_PATH/"data/test_imputed.csv")

print(train.columns)

def baseline_mean(train,test):
    # TASK1 of STAGE 1 
        baseline_mean = train['delivery_time_min'].mean()
        baseline_predict_mean = np.full(test.shape[0],baseline_mean)
    
        print("The baseline mean from training dataset:",baseline_mean)
        print(baseline_predict_mean.shape)
    
        baseline_rmse = root_mean_squared_error(test['delivery_time_min'],baseline_predict_mean)
        print("The root mean squared error of the base line:" ,baseline_rmse)


#TASK1 of STAGE 1 
baseline_mean(train,test)
merge_train_df = pd.merge(train,df_restuarant, on ='restaurant_id',how = 'left')

merge_test_df = pd.merge(test,df_restuarant, on ='restaurant_id',how = 'left')


freq_counts = merge_train_df['restaurant_id'].value_counts().to_dict()

print("******")

#TASK 2 of STAGE 1 - Feature Engineering
def build_features(df,freq_counts):
    df['order_hour'] = pd.to_datetime(df['order_ts']).dt.hour
    df['is_peak_hour'] = np.where((df['order_hour'] >= 19) & (df['order_hour'] <= 21),1,0)
    #print (train[['order_ts','order_hour','is_peak_hour']].head(10))
    #Create cylinical features
    df['hour_sin']= np.sin(2 * np.pi * df['order_hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['order_hour'] / 24)
    df['restaurant_freq'] = df['restaurant_id'].map(freq_counts).fillna(0)
    df['distance_peak_hour'] = df['distance_km'] * df['is_peak_hour']
    df['rain_indicator'] = df['weather'].isin (['rain','heavy_rain']).astype(int)
    df['distance_rain'] = df['distance_km'] * df['rain_indicator']
    df["distance_band"] = pd.cut(
    df["distance_km"],
    bins=[-float("inf"), 3, 7, float("inf")],
    labels=["Short", "Medium", "Long"])
    #print("*******************************")
    return df

feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts}
)


numeric_features = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "restaurant_freq",
    "distance_peak_hour",
    "distance_rain"
]

categorical_features = [
    "city",
    "weather",
    "distance_band"
]

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)

#print("The preprocessor",preprocessor)

from sklearn.linear_model import LinearRegression

linear_pipeline = Pipeline(
    steps=[
        ("features", feature_transformer),
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)

X_train = merge_train_df.drop(
    columns=["delivery_time_min"]
)

y_train = merge_train_df["delivery_time_min"]

X_test = merge_test_df.drop(
    columns=["delivery_time_min"]
)
y_test = merge_test_df["delivery_time_min"
                       ]
linear_pipeline.fit(X_train, y_train)
print("The model fitted successfully")

# Test feature transformation
X_features = feature_transformer.transform(X_train)

print("Feature transformation:", X_features.shape)

# Test preprocessing
X_processed = preprocessor.fit_transform(X_features)

print("Preprocessing:", X_processed.shape)

y_pred = linear_pipeline.predict(X_test)

print("Predictions:", y_pred[:5])

print("Linear metrics")
mean_error= mean_absolute_error(y_test,y_pred)
print("Mean Absoulte Error",mean_error)

rmse_f=root_mean_squared_error(y_test,y_pred)
print("RMSE_f:",rmse_f)

r2 = r2_score(y_test, y_pred)
print("R2 score:",r2)


X = linear_pipeline.named_steps[
    "preprocessor"
].transform(
    linear_pipeline.named_steps[
        "features"
    ].transform(X_train)
)

if hasattr(X, "toarray"):
    X = X.toarray()

X_with_intercept = np.column_stack([
    np.ones(len(X)),
    X
])

rank = np.linalg.matrix_rank(X_with_intercept)

expected_rank = X.shape[1] + 1

print("Matrix rank:", rank)
print("Expected rank:", expected_rank)

print("Full column rank:", rank == expected_rank)
#print("The preprocessor",preprocessor)



#########VALIDATION #####################
eta_train_df,eta_val_df = train_test_split(merge_train_df,test_size = 0.2, random_state = 42)
X_eta_train= eta_train_df.drop(columns = ['delivery_time_min'])
X_eta_val = eta_val_df.drop(columns = ['delivery_time_min'])
y_eta_train = eta_train_df['delivery_time_min']
y_eta_val = eta_val_df['delivery_time_min']

print("The shape of X_eta_train ",X_eta_train.shape)
print("The shape of X_eta_val",X_eta_val.shape)

#Call the baseline mean again for the validation
baseline_val_mean = y_eta_train.mean()
print("The baseline mean of the validation dataset:",baseline_val_mean)

baseline_val_predictions = np.full(
    shape=len(y_eta_val),
    fill_value=baseline_val_mean
)

baseline_val_rmse = root_mean_squared_error(y_eta_val,baseline_val_predictions)
print("The root mean squared error of the base line:" ,baseline_val_rmse)

linear_pipeline.fit(X_eta_train, y_eta_train)

linear_val_predictions = linear_pipeline.predict(X_eta_val)

linear_val_rmse = root_mean_squared_error(
    y_eta_val,
    linear_val_predictions
)

print("Linear Regression Validation RMSE:", linear_val_rmse)

print("**********KNN Neighbours regressor***************")
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.base import clone


knn_pipeline = Pipeline(steps=[
    ("features", clone(feature_transformer)),
    ("preprocessor", clone(preprocessor)),
    ("model", KNeighborsRegressor())
])
k_values = list(range(3, 32, 2))
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

param_grid = {
    "model__n_neighbors": k_values
}

knn_grid = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    n_jobs=-1,
    return_train_score=True,
    refit=True
)

knn_grid.fit(X_eta_train, y_eta_train)

knn_results = pd.DataFrame({
    "k": knn_grid.cv_results_["param_model__n_neighbors"],
    "mean_cv_rmse": -knn_grid.cv_results_["mean_test_score"],
    "std_cv_rmse": knn_grid.cv_results_["std_test_score"],
    "mean_train_rmse": -knn_grid.cv_results_["mean_train_score"],
    "rank": knn_grid.cv_results_["rank_test_score"]
})

print(knn_results.to_string(index=False))

#####Identify the best K 
best_k = knn_grid.best_params_["model__n_neighbors"]

best_knn_cv_rmse = -knn_grid.best_score_

print("Best k:", best_k)
print("Best KNN CV RMSE:", best_knn_cv_rmse)
best_knn_pipeline = knn_grid.best_estimator_    

#####calculate the KNN for validation 
knn_val_predictions = best_knn_pipeline.predict(X_eta_val)

knn_val_rmse = root_mean_squared_error(
    y_eta_val,
    knn_val_predictions
)

print("KNN Validation RMSE:", knn_val_rmse)

knn_improvement = (
    (baseline_val_rmse - knn_val_rmse)
    / baseline_val_rmse
) * 100

print("KNN Improvement:", knn_improvement)



model_comparison = pd.DataFrame({
    "Model": [
        "Baseline",
        "Linear Regression",
        "KNN Regression"
    ],
    "Validation_RMSE": [
        baseline_val_rmse,
        linear_val_rmse,
        knn_val_rmse
    ]
})

model_comparison["Improvement_Percentage"] = (
    (baseline_val_rmse - model_comparison["Validation_RMSE"])
    / baseline_val_rmse
) * 100

print(model_comparison.to_string(index=False))

#######co efficients comparison

print(linear_pipeline.named_steps.keys())
feature_names = linear_pipeline.named_steps[
    "preprocessor"
].get_feature_names_out()

print(feature_names)

coefficients = linear_pipeline.named_steps["model"].coef_

print(coefficients)
coefficient_table = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

coefficient_table["Absolute_Coefficient"] = (
    coefficient_table["Coefficient"].abs()
)

coefficient_table = coefficient_table.sort_values(
    by="Absolute_Coefficient",
    ascending=False
)

print(coefficient_table.to_string(index=False))
top_3_coefficients = coefficient_table.head(3)

print(top_3_coefficients.to_string(index=False))

encoder = (
    linear_pipeline.named_steps["preprocessor"]
    .named_transformers_["cat"]
    .named_steps["onehot"]
)

for feature, categories, drop_idx in zip(
    categorical_features,
    encoder.categories_,
    encoder.drop_idx_
):
    print("Feature:", feature)
    print("Categories:", categories)
    print("Reference category:", categories[drop_idx])
    print("-----------------------------")

scaler = (
    linear_pipeline.named_steps["preprocessor"]
    .named_transformers_["num"]
    .named_steps["scaler"]
)

distance_index = numeric_features.index("distance_km")

distance_std = scaler.scale_[distance_index]

distance_coefficient_original = 10.150752 / distance_std

print("Distance standard deviation:", distance_std)

print("Distance coefficient in minutes per km:",
      distance_coefficient_original)