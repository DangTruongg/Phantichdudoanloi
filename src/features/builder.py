import pandas as pd
import numpy as np
from ..data.loader import get_data_schema


def build_lag_features(df, lags=[1, 2, 3, 5], cols=None):
    schema = get_data_schema()
    if cols is None:
        cols = schema['sensor_cols']
    
    for col in cols:
        for lag in lags:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)
    
    return df


def build_rolling_features(df, windows=[5, 10], cols=None):
    schema = get_data_schema()
    if cols is None:
        cols = schema['sensor_cols']
    
    for col in cols:
        for w in windows:
            df[f'{col}_mean{w}'] = df[col].rolling(window=w).mean()
            df[f'{col}_std{w}'] = df[col].rolling(window=w).std()
    
    return df


def build_interaction_features(df):
    schema = get_data_schema()
    sensor_cols = schema['sensor_cols']
    
    df['TempDiff'] = df['Process temperature [K]'] - df['Air temperature [K]']
    df['TorqueSpeed_ratio'] = df['Torque [Nm]'] / (df['Rotational speed [rpm]'] + 1)
    
    return df


def build_statistical_features(df):
    schema = get_data_schema()
    sensor_cols = schema['sensor_cols']
    
    df['TempMean'] = df[['Air temperature [K]', 'Process temperature [K]']].mean(axis=1)
    df['SensorVariance'] = df[sensor_cols].var(axis=1)
    
    return df


def build_failure_context_features(df):
    schema = get_data_schema()
    failure_flags = schema['failure_flags']
    
    df['FailureCount'] = df[failure_flags].sum(axis=1)
    df['HasFailure'] = (df['FailureCount'] > 0).astype(int)
    
    return df


def build_all_features(df, config=None, use_lags=True):
    df = build_interaction_features(df)
    df = build_statistical_features(df)
    df = build_failure_context_features(df)
    
    if use_lags:
        schema = get_data_schema()
        sensor_cols = schema['sensor_cols']
        df = build_lag_features(df, lags=[1, 2, 3], cols=sensor_cols)
        df = build_rolling_features(df, windows=[5, 10], cols=sensor_cols)
    
    df = df.fillna(df.mean(numeric_only=True))
    return df.reset_index(drop=True)


def get_feature_columns(df):
    schema = get_data_schema()
    exclude = [schema['id_col'], schema['type_col'], schema['product_col'], 
               schema['target_classification'], schema['target_regression']]
    exclude.extend(schema['failure_flags'])
    
    feature_cols = [col for col in df.columns if col not in exclude]
    return feature_cols
