import pandas as pd
from sklearn.model_selection import train_test_split
import yaml
import logging
from pathlib import Path

def split_data(data: pd.DataFrame, test_size: float, random_state: int):
    train_data, test_data = train_test_split(data, 
                                             test_size=test_size, 
                                             random_state=random_state)
    
    return train_data, test_data
