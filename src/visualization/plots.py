import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd


COLORS = {
    'primary': '#4F6367',
    'secondary': '#EEF5DB',
    'accent': '#FE5F55'
}

COLOR_PALETTE = [COLORS['primary'], COLORS['accent'], COLORS['secondary']]


def set_style():
    sns.set_style("whitegrid")
    plt.rcParams['figure.facecolor'] = COLORS['secondary']
    plt.rcParams['font.family'] = 'sans-serif'


def plot_feature_distribution(df, feature, bins=30, title=""):
    set_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    
    ax.hist(df[feature], bins=bins, color=COLORS['primary'], alpha=0.7, edgecolor='black')
    ax.set_xlabel(feature, fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_facecolor(COLORS['secondary'])
    
    return fig


def plot_class_distribution(df, target_col, title=""):
    set_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    
    counts = df[target_col].value_counts()
    colors = [COLORS['accent'], COLORS['primary']]
    
    ax.bar(counts.index, counts.values, color=colors, alpha=0.8, edgecolor='black')
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_facecolor(COLORS['secondary'])
    
    for i, v in enumerate(counts.values):
        ax.text(i, v + 10, str(v), ha='center', fontsize=11, fontweight='bold')
    
    return fig


def plot_confusion_matrix(cm_df, title=""):
    set_style()
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='RdYlGn_r', cbar=True, ax=ax,
                xticklabels=cm_df.columns, yticklabels=cm_df.index, 
                annot_kws={'fontsize': 12}, cbar_kws={'label': 'Count'})
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    
    return fig


def plot_roc_curve(fpr, tpr, roc_auc, title=""):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC (AUC={roc_auc:.3f})',
                            line=dict(color=COLORS['accent'], width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random',
                            line=dict(color=COLORS['primary'], width=1, dash='dash')))
    
    fig.update_layout(
        title=title, xaxis_title='False Positive Rate', yaxis_title='True Positive Rate',
        plot_bgcolor=COLORS['secondary'], paper_bgcolor=COLORS['secondary'],
        font=dict(size=11), hovermode='closest', width=800, height=600
    )
    
    return fig


def plot_pr_curve(precision, recall, pr_auc, title=""):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(x=recall, y=precision, mode='lines', name=f'PR (AUC={pr_auc:.3f})',
                            line=dict(color=COLORS['accent'], width=2), fill='tozeroy'))
    
    fig.update_layout(
        title=title, xaxis_title='Recall', yaxis_title='Precision',
        plot_bgcolor=COLORS['secondary'], paper_bgcolor=COLORS['secondary'],
        font=dict(size=11), hovermode='closest', width=800, height=600
    )
    
    return fig


def plot_model_comparison(df_comparison, metric='F1', title=""):
    fig = px.bar(df_comparison, x='Model', y=metric, color='Model',
                color_discrete_sequence=COLOR_PALETTE if df_comparison.shape[0] <= 3 else None,
                title=title)
    
    fig.update_layout(
        plot_bgcolor=COLORS['secondary'], paper_bgcolor=COLORS['secondary'],
        font=dict(size=11), showlegend=True, height=600, width=900
    )
    fig.update_xaxes(tickangle=45)
    
    return fig


def plot_feature_importance(importance_df, top_n=20, title=""):
    set_style()
    fig, ax = plt.subplots(figsize=(10, 8))
    
    top_features = importance_df.head(top_n)
    ax.barh(range(len(top_features)), top_features['Importance'], color=COLORS['accent'], alpha=0.8)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['Feature'], fontsize=10)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    ax.set_facecolor(COLORS['secondary'])
    
    return fig


def plot_cluster_distribution(df_clustered, title=""):
    set_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    
    cluster_counts = df_clustered['Cluster'].value_counts().sort_index()
    colors_list = [COLORS['primary'], COLORS['accent'], COLORS['secondary']][:len(cluster_counts)]
    
    ax.bar(cluster_counts.index, cluster_counts.values, color=colors_list, alpha=0.8, edgecolor='black')
    ax.set_xlabel('Cluster', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_facecolor(COLORS['secondary'])
    
    for i, v in enumerate(cluster_counts.values):
        ax.text(i, v + 10, str(v), ha='center', fontsize=11, fontweight='bold')
    
    return fig


def plot_failure_rate_by_cluster(cluster_profile, title=""):
    fig = px.bar(cluster_profile, x='Cluster', y='FailureRate', title=title,
                color='Cluster', color_discrete_sequence=COLOR_PALETTE)
    
    fig.update_layout(
        plot_bgcolor=COLORS['secondary'], paper_bgcolor=COLORS['secondary'],
        font=dict(size=11), height=600, width=800
    )
    
    return fig


def plot_learning_curve(semi_supervised_results, title=""):
    data = []
    for label_ratio, result in semi_supervised_results.items():
        for key in ['metrics_supervised', 'metrics_semi_supervised']:
            approach = 'Supervised' if key == 'metrics_supervised' else 'Self-Training'
            metrics = result[key]
            data.append({
                'LabelRatio': f"{label_ratio*100:.0f}%",
                'Approach': approach,
                'F1': metrics['F1'],
                'Accuracy': metrics['Accuracy']
            })
    
    df = pd.DataFrame(data)
    
    fig = go.Figure()
    for approach in df['Approach'].unique():
        subset = df[df['Approach'] == approach].sort_values('LabelRatio')
        color = COLORS['accent'] if approach == 'Self-Training' else COLORS['primary']
        fig.add_trace(go.Scatter(x=subset['LabelRatio'], y=subset['F1'], 
                                mode='lines+markers', name=approach,
                                line=dict(color=color, width=2),
                                marker=dict(size=8)))
    
    fig.update_layout(
        title=title, xaxis_title='Label Ratio', yaxis_title='F1 Score',
        plot_bgcolor=COLORS['secondary'], paper_bgcolor=COLORS['secondary'],
        font=dict(size=11), height=600, width=900
    )
    
    return fig


def plot_sensor_correlation(df, sensor_cols, title=""):
    set_style()
    corr = df[sensor_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax,
                cbar_kws={'label': 'Correlation'}, square=True)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    return fig


def plot_regression_prediction(y_true, y_pred, title=""):
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.scatter(y_true, y_pred, alpha=0.6, color=COLORS['accent'], s=30, edgecolors=COLORS['primary'])
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
            'k--', lw=2, color=COLORS['primary'], label='Perfect Prediction')
    
    ax.set_xlabel('Actual Tool Wear [min]', fontsize=12)
    ax.set_ylabel('Predicted Tool Wear [min]', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_facecolor(COLORS['secondary'])
    
    return fig


def plot_anomaly_distribution(df_anomaly, title=""):
    set_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    
    anomaly_counts = df_anomaly['Anomaly'].value_counts()
    colors = [COLORS['primary'], COLORS['accent']]
    labels = ['Normal', 'Anomaly']
    
    ax.bar(labels, [anomaly_counts.get(0, 0), anomaly_counts.get(1, 0)], 
           color=colors, alpha=0.8, edgecolor='black')
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_facecolor(COLORS['secondary'])
    
    return fig


def plot_association_rules(rules, top_n=10, title=""):
    if len(rules) == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, 'No rules found', ha='center', va='center')
        return fig
    
    set_style()
    top_rules = rules.head(top_n).copy()
    top_rules['Rule'] = top_rules['antecedent_str'] + ' → ' + top_rules['consequent_str']
    top_rules = top_rules.sort_values('confidence', ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(range(len(top_rules)), top_rules['confidence'], color=COLORS['accent'], alpha=0.8)
    ax.set_yticks(range(len(top_rules)))
    ax.set_yticklabels(top_rules['Rule'], fontsize=9)
    ax.set_xlabel('Confidence', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_facecolor(COLORS['secondary'])
    
    return fig
