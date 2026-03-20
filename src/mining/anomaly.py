import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from ..data.loader import get_data_schema


def detect_anomalies_isolation_forest(df, config, contamination=0.05):
    schema = get_data_schema()
    sensor_cols_scaled = [col + '_scaled' for col in schema['sensor_cols']]
    
    X = df[sensor_cols_scaled].dropna()
    
    iso_forest = IsolationForest(contamination=contamination, random_state=config.get('random_seed', 42))
    anomalies = iso_forest.fit_predict(X)
    
    df_anomaly = df.loc[X.index].copy()
    df_anomaly['Anomaly'] = (anomalies == -1).astype(int)
    df_anomaly['AnomalyScore'] = iso_forest.score_samples(X)
    
    return df_anomaly, iso_forest


def get_anomaly_characteristics(df_anomaly):
    schema = get_data_schema()
    
    normal = df_anomaly[df_anomaly['Anomaly'] == 0]
    anomalies = df_anomaly[df_anomaly['Anomaly'] == 1]
    
    comparison = pd.DataFrame({
        'Normal_Mean': normal[schema['sensor_cols']].mean(),
        'Anomaly_Mean': anomalies[schema['sensor_cols']].mean(),
        'Normal_Std': normal[schema['sensor_cols']].std(),
        'Anomaly_Std': anomalies[schema['sensor_cols']].std(),
    })
    
    return comparison
