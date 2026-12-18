import pandas as pd
import logging
import os
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder, 
    MinMaxScaler, 
    OrdinalEncoder)
import joblib
from sklearn import logger, set_config

# set the transformer outputs to pandas
set_config(transform_output='pandas')

train_data = pd.read_csv('./data/preprocessed/train.csv')
test_data = pd.read_csv('./data/preprocessed/test.csv')

num_cols = ["age",
            "ratings",
            "pickup_time_minutes",
            "distance"]

nominal_cat_cols = ['weather',
                    'type_of_order',
                    'type_of_vehicle',
                    "festival",
                    "city_type",
                    "is_weekend",
                    "order_time_of_day"]

ordinal_cat_cols = ["traffic","distance_type"]

target_col = "time_taken"

# generate order for ordinal encoding

traffic_order = ["low","medium","high","jam"]

distance_type_order = ["short","medium","long","very_long"]




def drop_missing_values(data: pd.DataFrame) -> pd.DataFrame:

    df_dropped = data.dropna()

    missing_vals = df_dropped.isna().sum().sum()
    
    return df_dropped


    
def train_preprocessor(preprocessor, data: pd.DataFrame):
    # fit on the data
    preprocessor.fit(data)
    return preprocessor

def perform_transformations(preprocessor, data: pd.DataFrame):
    # transform the data
    transformed_data = preprocessor.transform(data)
    return transformed_data

def make_X_and_y(data:pd.DataFrame, target_column: str):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    return X, y

def join_X_and_y(X: pd.DataFrame, y: pd.Series):
    # join based on indexes
    joined_df = X.join(y,how='inner')
    return joined_df



preprocessor = ColumnTransformer(transformers=[
            ("scale", MinMaxScaler(), num_cols),
            ("nominal_encode", OneHotEncoder(drop="first",
                                            handle_unknown="ignore",
                                            sparse_output=False), nominal_cat_cols),
            ("ordinal_encode", OrdinalEncoder(categories=[traffic_order,
                                                          distance_type_order],
                                            encoded_missing_value=-999,
                                            handle_unknown="use_encoded_value",
                                            unknown_value=-1), ordinal_cat_cols)],
                                    remainder="passthrough",
                                    n_jobs=-1,
                                    verbose_feature_names_out=False)



# load the train and test data with missing values dropped
train_df = drop_missing_values(train_data)
    
test_df = drop_missing_values(test_data)
    
    # split the train and test data
X_train, y_train = make_X_and_y(data=train_df,target_column=target_col)
X_test, y_test = make_X_and_y(data=test_df, target_column=target_col)
    
    # fit the preprocessor on X_train
train_preprocessor(preprocessor=preprocessor, data=X_train)
    
    # transform the data
X_train_trans =  perform_transformations(preprocessor=preprocessor, data=X_train)

X_test_trans = perform_transformations(preprocessor=preprocessor, data=X_test)

    
    # join back X and y
train_trans_df = join_X_and_y(X_train_trans, y_train)
test_trans_df = join_X_and_y(X_test_trans, y_test)
    
    # save the transformed data

data_path = os.path.join("data","feature_engg")

os.makedirs(data_path,  exist_ok=True)

train_trans_df.to_csv(os.path.join(data_path, "train-transformed.csv"), index=False)
test_trans_df.to_csv(os.path.join(data_path, "test-transformed.csv"), index=False)

