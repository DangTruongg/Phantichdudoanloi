import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve


def classification_report_df(y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    df = pd.DataFrame(report).transpose()
    return df


def confusion_matrix_df(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    df = pd.DataFrame(cm, index=['No Failure', 'Failure'], 
                     columns=['Pred No Failure', 'Pred Failure'])
    return df


def get_roc_curve_data(y_true, y_proba):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc


def get_pr_curve_data(y_true, y_proba):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall, precision)
    return precision, recall, pr_auc


def compare_models_classification(results_dict):
    comparison = []
    for model_name, result in results_dict.items():
        metrics = result['metrics']
        metrics['Model'] = model_name
        comparison.append(metrics)
    
    df_comparison = pd.DataFrame(comparison)
    return df_comparison[['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC', 'PR_AUC']]


def compare_models_regression(results_dict):
    comparison = []
    for model_name, result in results_dict.items():
        metrics = result['metrics']
        metrics['Model'] = model_name
        comparison.append(metrics)
    
    df_comparison = pd.DataFrame(comparison)
    return df_comparison[['Model', 'MAE', 'RMSE', 'R2']]


def compare_semi_supervised_variants(semi_supervised_results):
    rows = []
    for label_ratio in sorted(semi_supervised_results.keys()):
        for approach in ['supervised', 'semi_supervised']:
            result = semi_supervised_results[label_ratio]
            metrics_key = f'metrics_{approach}' if approach == 'supervised' else 'metrics_semi_supervised'
            metrics = result[metrics_key]
            
            row = {
                'Label_Ratio': f"{label_ratio*100:.0f}%",
                'Approach': 'Supervised' if approach == 'supervised' else 'Self-Training',
                'Accuracy': metrics['Accuracy'],
                'F1': metrics['F1'],
                'PR_AUC': metrics['PR_AUC'],
                'ROC_AUC': metrics['ROC_AUC']
            }
            rows.append(row)
    
    return pd.DataFrame(rows)


def calculate_metric_improvements(baseline_metrics, experiment_metrics):
    improvements = {}
    for metric in baseline_metrics.keys():
        baseline = baseline_metrics[metric]
        experiment = experiment_metrics[metric]
        improvement = ((experiment - baseline) / (abs(baseline) + 1e-6)) * 100
        improvements[metric] = improvement
    
    return improvements
