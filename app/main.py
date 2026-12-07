import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.Cleaning import clean_orders,flag_outliers,impute_train_test
from src.AssertValidation import validate_orders
from src.Analysis import merge_analysis

BASEPATH = Path("C:/Users/kotha/OneDrive/Documents/CapstoneProject/data/raw")

#Read the order file and load into a dataframe
df_order = pd.read_csv(BASEPATH/"orders.csv", keep_default_na=False,na_values=[""])

#Call the cleaning python program to clean the orders files
df_cleaned = clean_orders(df_order)
print (len(df_cleaned))
print(df_cleaned['city'].unique())

#assert check after the initial validation
print(validate_orders(df_cleaned))

#Train and test split
train,test = train_test_split(df_cleaned,test_size=0.2,random_state= 42,stratify= df_cleaned["cancelled"])

train = train.reset_index(drop = True)
test = test.reset_index(drop = True)

print("Training Rows:",len(train))
print("Testing Rows:", len(test))

# Calulcate the IQR value and calculate the new column for outlier detection
train_outlier,test_outlier = flag_outliers(train,test)

#write it to the csv file
train_outlier.to_csv("/data/train.csv", index=False)
test_outlier.to_csv("/data/test.csv", index=False)

#Calculate imputed train and test datasets
train_imputed,test_imputed = impute_train_test(train_outlier,test_outlier)

train_imputed.to_csv("data/train_imputed.csv", index=False)
test_imputed.to_csv("data/test_imputed.csv", index=False)

print("Impute files created successfully")

#6. Read  the restaurants.csv and customers.csv into a dataframe 

df_customer = pd.read_csv(BASEPATH/"customers.csv")
df_restaurant = pd.read_csv(BASEPATH/"restaurants.csv")

merged_df,city_weather_summary,city_delivery_summary = merge_analysis (train_imputed,df_restaurant,df_customer)
print (city_weather_summary)
print(city_delivery_summary)