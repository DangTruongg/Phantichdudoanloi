import sys
import os
import pandas as pd
import numpy as np
import pickle
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_config, load_data, get_data_schema
from src.data.cleaner import preprocess
from src.features.builder import build_all_features, get_feature_columns
from src.mining.association import create_transaction_database, create_itemset_matrix, mine_frequent_itemsets, extract_rules, get_failure_related_rules
from src.mining.clustering import cluster_machines, profile_clusters
from src.mining.anomaly import detect_anomalies_isolation_forest
from src.models.supervised import train_classification_model, predict_classification, evaluate_classification
from src.models.supervised import train_regression_model, predict_regression, evaluate_regression
from src.models.semi_supervised import semi_supervised_classification
from src.evaluation.metrics import compare_models_classification, compare_models_regression, compare_semi_supervised_variants


def ensure_dirs():
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)
    Path('outputs/tables').mkdir(parents=True, exist_ok=True)
    Path('outputs/models').mkdir(parents=True, exist_ok=True)
    Path('outputs/reports').mkdir(parents=True, exist_ok=True)


def load_or_preprocess_data(config):
    print("\n=== Loading & Preprocessing Data ===")
    df = load_data(config)
    print(f"Loaded data shape: {df.shape}")
    
    df_processed, scaler = preprocess(df, config, fit=True)
    print(f"Processed data shape: {df_processed.shape}")
    
    with open('data/processed/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    return df_processed


def load_or_build_features(df_processed, config):
    print("\n=== Building Features ===")
    
    schema = get_data_schema()
    
    target_col_class = schema['target_classification']
    target_col_reg = schema['target_regression']
    
    y_series_class = df_processed[target_col_class].copy()
    y_series_reg = df_processed[target_col_reg].copy()
    
    df_features = build_all_features(df_processed, config, use_lags=True)
    
    df_features[target_col_class] = y_series_class[:len(df_features)]
    df_features[target_col_reg] = y_series_reg[:len(df_features)]
    
    print(f"Features shape: {df_features.shape}")
    
    train_size = int(config['preprocessing']['train_test_split'] * len(df_features))
    
    df_train = df_features.iloc[:train_size].copy()
    df_test = df_features.iloc[train_size:].copy()
    
    feature_cols = get_feature_columns(df_features)
    
    X_train = df_train[feature_cols]
    y_train = df_train[target_col_class]
    y_train_reg = df_train[target_col_reg]
    
    X_test = df_test[feature_cols]
    y_test = df_test[target_col_class]
    y_test_reg = df_test[target_col_reg]
    
    X_train.to_parquet('data/processed/X_train.parquet', index=False)
    y_train.to_frame().to_parquet('data/processed/y_train_classification.parquet', index=False)
    y_train_reg.to_frame().to_parquet('data/processed/y_train_regression.parquet', index=False)
    
    X_test.to_parquet('data/processed/X_test.parquet', index=False)
    y_test.to_frame().to_parquet('data/processed/y_test_classification.parquet', index=False)
    y_test_reg.to_frame().to_parquet('data/processed/y_test_regression.parquet', index=False)
    
    with open('data/processed/feature_columns.pkl', 'wb') as f:
        pickle.dump(feature_cols, f)
    
    df_features.to_parquet('data/processed/data_processed.parquet', index=False)
    
    return X_train, y_train, y_train_reg, X_test, y_test, y_test_reg, feature_cols, df_features


def perform_mining(df_features, config):
    print("\n=== Mining & Clustering ===")
    
    transactions = create_transaction_database(df_features, config)
    df_matrix, items = create_itemset_matrix(transactions)
    
    frequent_itemsets = mine_frequent_itemsets(df_matrix, config)
    print(f"Frequent itemsets: {len(frequent_itemsets)}")
    
    rules = extract_rules(frequent_itemsets, config)
    print(f"Association rules: {len(rules)}")
    
    if len(rules) > 0:
        rules.to_csv('outputs/tables/03_association_rules.csv', index=False)
    
    df_clustered, kmeans = cluster_machines(df_features, config)
    cluster_profile = profile_clusters(df_clustered, config)
    cluster_profile.to_csv('outputs/tables/03_cluster_profiles.csv', index=False)
    
    with open('outputs/models/kmeans.pkl', 'wb') as f:
        pickle.dump(kmeans, f)
    
    df_anomaly, iso_forest = detect_anomalies_isolation_forest(df_clustered, config)
    
    with open('outputs/models/iso_forest.pkl', 'wb') as f:
        pickle.dump(iso_forest, f)
    
    df_clustered.to_parquet('data/processed/data_clustered.parquet', index=False)
    
    return rules, cluster_profile, df_clustered, frequent_itemsets


def train_classification_models(X_train, y_train, X_test, y_test, config):
    print("\n=== Training Classification Models ===")
    
    model_names = ['logistic_regression', 'random_forest', 'xgboost', 'lightgbm']
    results = {}
    
    for name in model_names:
        print(f"Training {name}...")
        model = train_classification_model(X_train, y_train.values, name, config)
        y_pred, y_proba = predict_classification(model, X_test)
        metrics = evaluate_classification(y_test.values, y_pred, y_proba)
        
        results[name] = {
            'model': model,
            'metrics': metrics,
            'y_pred': y_pred,
            'y_proba': y_proba
        }
        
        print(f"  F1: {metrics['F1']:.4f}, PR-AUC: {metrics['PR_AUC']:.4f}")
        
        with open(f'outputs/models/{name}_classifier.pkl', 'wb') as f:
            pickle.dump(model, f)
    
    df_comp = compare_models_classification(results)
    df_comp.to_csv('outputs/tables/04_classification_comparison.csv', index=False)
    
    return results, df_comp


def train_regression_models(X_train, y_train, X_test, y_test, config):
    print("\n=== Training Regression Models ===")
    
    model_names = ['linear_regression', 'random_forest', 'xgboost', 'lightgbm']
    results = {}
    
    for name in model_names:
        print(f"Training {name}...")
        model = train_regression_model(X_train, y_train.values, name, config)
        y_pred = predict_regression(model, X_test)
        metrics = evaluate_regression(y_test.values, y_pred)
        
        results[name] = {
            'model': model,
            'metrics': metrics,
            'y_pred': y_pred
        }
        
        print(f"  RMSE: {metrics['RMSE']:.4f}, MAE: {metrics['MAE']:.4f}")
        
        with open(f'outputs/models/{name}_regressor.pkl', 'wb') as f:
            pickle.dump(model, f)
    
    df_comp = compare_models_regression(results)
    df_comp.to_csv('outputs/tables/04_regression_comparison.csv', index=False)
    
    return results, df_comp


def train_semi_supervised_models(X_train, y_train, X_test, y_test, config):
    print("\n=== Training Semi-Supervised Models ===")
    
    label_ratios = config['semi_supervised']['label_ratios']
    model_name = 'xgboost'
    results = {}
    
    for ratio in label_ratios:
        print(f"Label ratio {ratio*100:.0f}%...")
        result = semi_supervised_classification(X_train, y_train, X_test, y_test, ratio, model_name, config)
        results[ratio] = result
        
        sup_f1 = result['metrics_supervised']['F1']
        semi_f1 = result['metrics_semi_supervised']['F1']
        print(f"  Supervised F1: {sup_f1:.4f}, Semi-supervised F1: {semi_f1:.4f}")
    
    df_comp = compare_semi_supervised_variants(results)
    df_comp.to_csv('outputs/tables/04b_semi_supervised_comparison.csv', index=False)
    
    return results, df_comp


def main():
    print("\n" + "="*60)
    print("AI4I 2020 Predictive Maintenance - Full Pipeline")
    print("="*60)
    
    config = load_config('configs/params.yaml')
    ensure_dirs()
    
    start_time = time.time()
    
    df_processed = load_or_preprocess_data(config)
    X_train, y_train, y_train_reg, X_test, y_test, y_test_reg, feature_cols, df_features = load_or_build_features(df_processed, config)
    
    rules, cluster_profile, df_clustered, frequent_itemsets = perform_mining(df_features, config)
    cls_results, df_cls_comp = train_classification_models(X_train, y_train, X_test, y_test, config)
    reg_results, df_reg_comp = train_regression_models(X_train, y_train_reg, X_test, y_test_reg, config)
    semi_results, df_semi_comp = train_semi_supervised_models(X_train, y_train, X_test, y_test, config)
    
    elapsed = time.time() - start_time
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"\nTotal time: {elapsed:.2f}s ({elapsed/60:.2f}m)")
    print(f"\nResults saved to outputs/:")
    print(f"  - figures/: Visualizations")
    print(f"  - tables/: CSV result files")
    print(f"  - models/: Trained model files")
    print(f"  - reports/: Final reports")
    
    return config, cls_results, reg_results, semi_results


if __name__ == "__main__":
    main()
