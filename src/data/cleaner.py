import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from .loader import get_data_schema


def check_data_quality(df):
    return {
        'duplicates': df.duplicated().sum(),
        'missing_values': df.isnull().sum().sum(),
        'numeric_cols': df.select_dtypes(include=[np.number]).columns.tolist()
    }


def remove_duplicates(df):
    return df.drop_duplicates().reset_index(drop=True)


def encode_type(df):
    df['Type_encoded'] = pd.Categorical(df['Type']).codes
    return df


def bin_sensors(df, config):
    schema = get_data_schema()
    bins_config = config['preprocessing']['sensor_bins']
    
    sensor_mapping = {
        'Air temperature [K]': 'AirTemp_bin',
        'Process temperature [K]': 'ProcTemp_bin',
        'Rotational speed [rpm]': 'RotSpeed_bin',
        'Torque [Nm]': 'Torque_bin'
    }
    
    for col, bin_col in sensor_mapping.items():
        if col in ['Air temperature [K]', 'Process temperature [K]']:
            n_bins = bins_config['temperature']
        elif col == 'Rotational speed [rpm]':
            n_bins = bins_config['rotational_speed']
        else:
            n_bins = bins_config['torque']
        
        df[bin_col] = pd.qcut(df[col], q=n_bins, labels=False, duplicates='drop')
    
    return df


def scale_features(df, scaler=None, fit=True):
    schema = get_data_schema()
    sensor_cols = schema['sensor_cols']
    
    if fit:
        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(df[sensor_cols])
    else:
        if scaler is None:
            raise ValueError("Scaler required when fit=False")
        scaled_values = scaler.transform(df[sensor_cols])
    
    for i, col in enumerate(sensor_cols):
        df[col + '_scaled'] = scaled_values[:, i]
    
    return df, scaler


def preprocess(df, config, scaler=None, fit=True):
    df = remove_duplicates(df)
    df = encode_type(df)
    df = bin_sensors(df, config)
    df, scaler = scale_features(df, scaler, fit)
    
    return df, scaler
