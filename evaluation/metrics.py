from sklearn.metrics import silhouette_score, f1_score, roc_auc_score, accuracy_score, classification_report
import pandas as pd

def evaluate_clustering(features, labels):
    """
    Evaluates clustering model using Silhouette Score.
    """
    if len(features) > 10000:
        # Subsample for faster silhouette score
        sample_indices = pd.Series(range(len(features))).sample(10000, random_state=42).index
        features = features.iloc[sample_indices]
        labels = labels[sample_indices]
        
    score = silhouette_score(features, labels)
    return score

def evaluate_classification(y_true, y_pred, y_prob=None):
    """
    Evaluates classification model using accuracy, F1, and AUC if available.
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0)
    }
    
    if y_prob is not None:
        if len(y_prob.shape) > 1 and y_prob.shape[1] > 2:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob, multi_class='ovr')
        elif len(y_prob.shape) == 1 or y_prob.shape[1] == 2:
            prob_to_use = y_prob[:, 1] if len(y_prob.shape) == 2 else y_prob
            metrics['roc_auc'] = roc_auc_score(y_true, prob_to_use)
            
    return metrics
