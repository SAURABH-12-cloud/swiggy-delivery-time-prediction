import pandas as pd
from sklearn.model_selection import train_test_split
import yaml
import logging
from pathlib import Path
import os

# fetch the data from data/raw
test_size = yaml.safe_load(open('params.yaml', 'r'))['data_preparation']['test_size']

cleaned_data = pd.read_csv('./data/raw/cleaned_data.csv')
train_data, test_data = train_test_split(cleaned_data, test_size=test_size, random_state=42)

# save the train and test data to data/processed

data_path = os.path.join("data","preprocessed")

os.makedirs(data_path , exist_ok=True)

train_data.to_csv(os.path.join(data_path, "train.csv"), index=False)
test_data.to_csv(os.path.join(data_path, "test.csv"), index=False)
