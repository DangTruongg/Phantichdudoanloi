import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from ..data.loader import get_data_schema


def cluster_machines(df, config):
    schema = get_data_schema()
    sensor_cols_scaled = [col + '_scaled' for col in schema['sensor_cols']]
    
    X = df[sensor_cols_scaled].dropna()
    
    n_clusters = config['mining']['clustering']['n_clusters']
    kmeans = KMeans(n_clusters=n_clusters, random_state=config.get('random_seed', 42), n_init=10)
    
    clusters = kmeans.fit_predict(X)
    
    df_clustered = df.loc[X.index].copy()
    df_clustered['Cluster'] = clusters
    
    return df_clustered, kmeans


def profile_clusters(df_clustered, config):
    schema = get_data_schema()
    sensor_cols = schema['sensor_cols']
    failure_flags = schema['failure_flags']
    
    profiles = []
    
    for cluster_id in sorted(df_clustered['Cluster'].unique()):
        cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
        
        profile = {
            'Cluster': cluster_id,
            'Size': len(cluster_data),
            'FailureRate': cluster_data[schema['target_classification']].mean(),
            'MeanToolWear': cluster_data[schema['target_regression']].mean(),
        }
        
        for col in sensor_cols:
            profile[f'{col}_mean'] = cluster_data[col].mean()
        
        for flag in failure_flags:
            profile[f'{flag}_rate'] = cluster_data[flag].mean()
        
        profiles.append(profile)
    
    return pd.DataFrame(profiles)


def get_cluster_stats(df_clustered):
    stats = df_clustered.groupby('Cluster').agg({
        'Machine failure': ['count', 'sum', 'mean'],
        'Tool wear [min]': ['mean', 'std', 'min', 'max'],
        'Rotational speed [rpm]': ['mean', 'std'],
        'Torque [Nm]': ['mean', 'std']
    }).round(3)
    
    return stats
