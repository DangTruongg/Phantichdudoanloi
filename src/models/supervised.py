import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
import xgboost as xgb
import lightgbm as lgb

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_classification_model(X_train, y_train, model_name, config):
    X_train = X_train.copy()
    X_train.columns = [col.replace('[', '').replace(']', '').replace('<', '').replace('>', '').replace(' ', '_') for col in X_train.columns]
    
    model_params = None
    for m in config['modeling']['classification']['models']:
        if m['name'] == model_name:
            model_params = m['hyperparams'].copy()
            break
    
    if model_params is None:
        raise ValueError(f"Unknown model: {model_name}")
    
    if model_name == 'logistic_regression':
        model = LogisticRegression(random_state=config['random_seed'], **model_params)
    elif model_name == 'random_forest':
        model = RandomForestClassifier(random_state=config['random_seed'], **model_params)
    elif model_name == 'xgboost':
        xgb_params = {k: v for k, v in model_params.items() if k != 'class_weight'}
        model = xgb.XGBClassifier(random_state=config['random_seed'], **xgb_params, use_label_encoder=False, eval_metric='logloss')
    elif model_name == 'lightgbm':
        lgb_params = {k: v for k, v in model_params.items() if k != 'class_weight'}
        model = lgb.LGBMClassifier(random_state=config['random_seed'], **lgb_params, verbose=-1)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model.fit(X_train, y_train)
    return model


def predict_classification(model, X_test):
    X_test = X_test.copy()
    X_test.columns = [col.replace('[', '').replace(']', '').replace('<', '').replace('>', '').replace(' ', '_') for col in X_test.columns]
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return y_pred, y_proba


def evaluate_classification(y_true, y_pred, y_proba):
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'ROC_AUC': roc_auc_score(y_true, y_proba),
        'PR_AUC': average_precision_score(y_true, y_proba),
    }
    return metrics


def train_regression_model(X_train, y_train, model_name, config):
    X_train = X_train.copy()
    X_train.columns = [col.replace('[', '').replace(']', '').replace('<', '').replace('>', '').replace(' ', '_') for col in X_train.columns]
    
    model_params = None
    for m in config['modeling']['regression']['models']:
        if m['name'] == model_name:
            model_params = m['hyperparams']
            break
    
    if model_params is None:
        raise ValueError(f"Unknown model: {model_name}")
    
    if model_name == 'linear_regression':
        model = LinearRegression(**model_params)
    elif model_name == 'random_forest':
        model = RandomForestRegressor(random_state=config['random_seed'], **model_params)
    elif model_name == 'xgboost':
        model = xgb.XGBRegressor(random_state=config['random_seed'], **model_params)
    elif model_name == 'lightgbm':
        model = lgb.LGBMRegressor(random_state=config['random_seed'], **model_params, verbose=-1)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model.fit(X_train, y_train)
    return model


def predict_regression(model, X_test):
    X_test = X_test.copy()
    X_test.columns = [col.replace('[', '').replace(']', '').replace('<', '').replace('>', '').replace(' ', '_') for col in X_test.columns]
    y_pred = model.predict(X_test)
    return y_pred


def evaluate_regression(y_true, y_pred):
    metrics = {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred),
    }
    return metrics


def get_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        return feature_importance_df
    return None
