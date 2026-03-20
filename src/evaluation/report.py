import pandas as pd
import numpy as np
from datetime import datetime


def generate_classification_report(test_results, train_time):
    report = {
        'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'TrainingTime': f"{train_time:.2f}s",
        'TestSamples': test_results.get('n_test', 'N/A'),
    }
    
    summary = pd.DataFrame([report])
    return summary


def generate_model_comparison_table(classification_results, regression_results):
    classification_df = pd.DataFrame(classification_results)
    regression_df = pd.DataFrame(regression_results)
    
    return {
        'classification': classification_df,
        'regression': regression_df
    }


def summarize_mining_results(frequent_itemsets, rules, cluster_profile):
    mining_summary = {
        'FrequentItemsets': len(frequent_itemsets),
        'TopRules': len(rules) if len(rules) > 0 else 0,
        'Clusters': len(cluster_profile),
        'FailureRelatedRules': rules[rules['consequent_str'].str.contains('FAILURE', na=False)].shape[0] 
                                if len(rules) > 0 else 0
    }
    
    return pd.DataFrame([mining_summary])


def create_summary_statistics(df_original, df_clustered=None):
    summary = {
        'TotalRecords': len(df_original),
        'FailureInstances': df_original['Machine failure'].sum(),
        'FailureRate': f"{df_original['Machine failure'].mean()*100:.2f}%",
        'AvgToolWear': f"{df_original['Tool wear [min]'].mean():.2f}",
    }
    
    if df_clustered is not None:
        summary['ClustersIdentified'] = df_clustered['Cluster'].nunique()
        summary['AnomaliesDetected'] = df_clustered['Anomaly'].sum() if 'Anomaly' in df_clustered.columns else 'N/A'
    
    return pd.DataFrame([summary])


def save_results_to_excel(output_path, results_dict):
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        for sheet_name, df in results_dict.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
