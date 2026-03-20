import pandas as pd
import numpy as np
from sklearn.base import clone
from .supervised import train_classification_model, predict_classification, evaluate_classification


class SelfTrainingClassifier:
    def __init__(self, base_model, threshold=0.95, max_iter=20, batch_size=50):
        self.base_model = base_model
        self.threshold = threshold
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.model = None
        self.training_history = []
    
    def fit(self, X_labeled, y_labeled, X_unlabeled):
        clean_cols = lambda x: [col.replace('[', '').replace(']', '').replace('<', '').replace('>', '').replace(' ', '_') for col in x.columns]
        
        X_train = X_labeled.copy()
        X_train.columns = clean_cols(X_train)
        X_unlabeled = X_unlabeled.copy()
        X_unlabeled.columns = clean_cols(X_unlabeled)
        y_train = y_labeled.copy()
        
        for iteration in range(self.max_iter):
            self.model = clone(self.base_model)
            self.model.fit(X_train, y_train)
            
            y_proba = self.model.predict_proba(X_unlabeled)
            y_pred_unlabeled = self.model.predict(X_unlabeled)
            
            max_proba = y_proba.max(axis=1)
            confident_mask = max_proba >= self.threshold
            
            if confident_mask.sum() == 0:
                break
            
            X_confident = X_unlabeled.iloc[confident_mask].copy()
            y_confident = y_pred_unlabeled[confident_mask]
            
            X_train = pd.concat([X_train, X_confident], ignore_index=True)
            y_train = np.concatenate([y_train, y_confident])
            X_unlabeled = X_unlabeled.iloc[~confident_mask].copy()
            
            self.training_history.append({
                'iteration': iteration + 1,
                'newly_labeled': confident_mask.sum(),
                'total_labeled': len(y_train),
                'remaining_unlabeled': len(X_unlabeled)
            })
            
            if len(X_unlabeled) == 0:
                break
        
        self.model = clone(self.base_model)
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)


def semi_supervised_classification(X_train, y_train, X_test, y_test, 
                                   label_ratio, model_name, config):
    np.random.seed(config['random_seed'])
    
    n_labeled = int(len(X_train) * label_ratio)
    labeled_indices = np.random.choice(len(X_train), size=n_labeled, replace=False)
    unlabeled_indices = np.setdiff1d(np.arange(len(X_train)), labeled_indices)
    
    X_labeled = X_train.iloc[labeled_indices].reset_index(drop=True)
    y_labeled = y_train.iloc[labeled_indices].reset_index(drop=True)
    X_unlabeled = X_train.iloc[unlabeled_indices].reset_index(drop=True)
    
    base_model_supervised = train_classification_model(X_labeled, y_labeled, model_name, config)
    y_pred_supervised, y_proba_supervised = predict_classification(base_model_supervised, X_test)
    metrics_supervised = evaluate_classification(y_test, y_pred_supervised, y_proba_supervised)
    
    base_model = train_classification_model(X_labeled, y_labeled, model_name, config)
    
    st_classifier = SelfTrainingClassifier(
        base_model=clone(base_model),
        threshold=config['semi_supervised']['self_training']['threshold'],
        max_iter=config['semi_supervised']['self_training']['max_iter']
    )
    st_classifier.fit(X_labeled.copy(), y_labeled.values.ravel(), X_unlabeled.copy())
    
    y_pred_semi, y_proba_semi = predict_classification(st_classifier.model, X_test)
    metrics_semi = evaluate_classification(y_test, y_pred_semi, y_proba_semi)
    
    return {
        'label_ratio': label_ratio,
        'metrics_supervised': metrics_supervised,
        'metrics_semi_supervised': metrics_semi,
        'model_supervised': base_model_supervised,
        'model_semi_supervised': st_classifier.model,
        'training_history': st_classifier.training_history,
        'n_labeled': n_labeled,
        'n_unlabeled': len(X_unlabeled)
    }
