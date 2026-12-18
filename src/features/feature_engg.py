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


# load the data
def load_data(data_path: str) -> pd.DataFrame:
    return pd.read_csv(data_path)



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



# Drop missing values
def drop_missing_values(data: pd.DataFrame) -> pd.DataFrame:

    return data.dropna()


 # Separate independent and dependent variables   
def make_X_and_y(data: pd.DataFrame, target_column: str):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    return X, y


# Create the preprocessor
def create_preprocessor():

    preprocessor = ColumnTransformer(
        transformers=[
            ("scale", MinMaxScaler(), num_cols),

            ("nominal_encode", OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False
            ), nominal_cat_cols),

            ("ordinal_encode", OrdinalEncoder(
                categories=[traffic_order, distance_type_order],
                encoded_missing_value=-999,
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ), ordinal_cat_cols)
        ],
        remainder="passthrough",
        n_jobs=-1,
        verbose_feature_names_out=False
    )

    return preprocessor




# Fit the preprocessor on training data
def train_preprocessor(preprocessor, data: pd.DataFrame):
    preprocessor.fit(data)
    return preprocessor

# Transform the data
def perform_transformations(preprocessor, data: pd.DataFrame):
    transformed_data = preprocessor.transform(data)
    return transformed_data

# Join X and y based on indexes
def join_X_and_y(X: pd.DataFrame, y: pd.Series):
    joined_df = X.join(y,how='inner')
    return joined_df


# Save the transformed data
def save_data(data: pd.DataFrame, data_path: str, file_name: str):
    os.makedirs(data_path, exist_ok=True)
    data.to_csv(os.path.join(data_path, file_name), index=False)



def main():

    # Load the train and test data
    train_data = load_data(data_path="./data/processed/train.csv")
    test_data = load_data(data_path="./data/processed/test.csv")

    # Drop missing values
    train_df = drop_missing_values(data=train_data)
    test_df = drop_missing_values(data=test_data)

    # Split the train and test data into X and y
    X_train, y_train = make_X_and_y(
        data=train_df, target_column=target_col
    )

    X_test, y_test = make_X_and_y(
        data=test_df, target_column=target_col
    )

    # Create the preprocessor
    preprocessor = create_preprocessor()

    # Fit the preprocessor on X_train
    preprocessor = train_preprocessor(
        preprocessor=preprocessor, data=X_train
    )

    # Transform the training data
    X_train_trans = perform_transformations(
        preprocessor=preprocessor, data=X_train
    )

    # Transform the testing data
    X_test_trans = perform_transformations(
        preprocessor=preprocessor, data=X_test
    )

    # Join back X and y
    train_trans_df = join_X_and_y(X=X_train_trans, y=y_train)
    test_trans_df = join_X_and_y(X=X_test_trans, y=y_test)

    # Define the output directory
    data_path = os.path.join("data", "feature_engg")

    # Save the transformed data
    save_data(
        data=train_trans_df,
        data_path=data_path,
        file_name="train-transformed.csv"
    )

    save_data(
        data=test_trans_df,
        data_path=data_path,
        file_name="test-transformed.csv"
    )


if __name__ == "__main__":
    main()