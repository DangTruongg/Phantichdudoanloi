import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import os


def load_config(config_path="configs/params.yaml"):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        for parent in Path.cwd().parents:
            candidate = parent / config_path
            if candidate.exists():
                config_path = candidate
                break
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    config['_project_root'] = config_path.parent.parent if config_path.name == 'params.yaml' else config_path.parent
    return config


def load_data(config):
    raw_data_path = config['paths']['raw_data']
    
    data_file = None
    for parent in [Path.cwd()] + list(Path.cwd().parents):
        candidate = parent / raw_data_path
        if candidate.exists():
            data_file = candidate
            break
    
    if data_file is None:
        raise FileNotFoundError(f"Cannot find {raw_data_path} from {Path.cwd()}")
    
    df = pd.read_csv(data_file)
    return df.reset_index(drop=True)


def get_data_schema():
    return {
        'sensor_cols': ['Air temperature [K]', 'Process temperature [K]', 
                       'Rotational speed [rpm]', 'Torque [Nm]'],
        'failure_flags': ['TWF', 'HDF', 'PWF', 'OSF', 'RNF'],
        'target_classification': 'Machine failure',
        'target_regression': 'Tool wear [min]',
        'id_col': 'UDI',
        'type_col': 'Type',
        'product_col': 'Product ID'
    }


def summarize_data(df):
    schema = get_data_schema()
    return {
        'shape': df.shape,
        'dtypes': df.dtypes.to_dict(),
        'missing': df.isnull().sum().to_dict(),
        'class_balance_failure': df[schema['target_classification']].value_counts().to_dict(),
        'failure_types_dist': df[schema['failure_flags']].sum().to_dict()
    }
