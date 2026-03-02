import shap
import matplotlib.pyplot as plt
import os
import numpy as np

def generate_shap_explanations(model, X, output_dir='evaluation/plots', model_type='rf'):
    """
    Generates SHAP summary plots for the given model.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Subsample for explanation to avoid slow execution
    if len(X) > 1000:
        X_sample = shap.sample(X, 1000)
    else:
        X_sample = X
        
    if model_type == 'rf' or model_type == 'xgb':
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        # Plot summary
        plt.figure()
        if isinstance(shap_values, list):
            # Muti-class
            shap.summary_plot(shap_values, X_sample, show=False)
        else:
            shap.summary_plot(shap_values, X_sample, show=False)
            
        plt.savefig(os.path.join(output_dir, f'shap_summary_{model_type}.png'), bbox_inches='tight')
        plt.close()

def profile_clusters(features_with_segments_df, output_path='evaluation/cluster_profiles.csv'):
    """
    Profiles the characteristics of each cluster (mean financials, location indices, etc.)
    and saves to CSV for dashboard consumption.
    """
    num_cols = features_with_segments_df.select_dtypes(include=['number']).columns.tolist()
    profile = features_with_segments_df.groupby('segment')[num_cols].mean()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    profile.to_csv(output_path)
    return profile
