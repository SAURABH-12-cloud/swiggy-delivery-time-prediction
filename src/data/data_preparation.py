import pandas as pd
from sklearn.model_selection import train_test_split
import yaml
import logging
from pathlib import Path
import os

# fetch the data from data/raw
def load_data(data_path: str) -> pd.DataFrame:
    return pd.read_csv(data_path)


# fetch the test size from params.yaml
def load_params(params_path: str) -> float:
    params = yaml.safe_load(open(params_path, 'r'))
    return params['data_preparation']['test_size']


def split_data(data: pd.DataFrame, test_size: float):
    train_data, test_data = train_test_split(data, test_size=test_size, random_state=42)
    return train_data, test_data


# save the train and test data to data/processed
def save_data(data: pd.DataFrame, data_path: str, file_name: str):
    os.makedirs(data_path, exist_ok=True)
    data.to_csv(os.path.join(data_path, file_name), index=False)


def main():
    # Load the data
    cleaned_data = load_data(data_path="./data/raw/cleaned_data.csv")

    # Load the test size from params.yaml
    test_size = load_params(params_path="params.yaml")

    # Split the data into train and test sets
    train_data, test_data = split_data(data=cleaned_data, test_size=test_size)

    # Save the train and test data to data/processed
    data_path = os.path.join("data", "preprocessed")

    save_data(data=train_data, data_path=data_path, file_name="train.csv")
    save_data(data=test_data, data_path=data_path, file_name="test.csv")

if __name__ == '__main__':
    main()