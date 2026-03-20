import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score


def evaluate_model(model, X_test, y_test, X_train=None, y_train=None, cv=5):
    """
    Evalúa un modelo y retorna un diccionario con todas las métricas.
    Si X_train y y_train se proporcionan, también calcula cross-validation.
    """
    y_pred = model.predict(X_test)

    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'Recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
    }

    # Cross-validation sobre los datos de entrenamiento
    if X_train is not None and y_train is not None:
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
        metrics['CV Score (media)'] = cv_scores.mean()
        metrics['CV Score (std)'] = cv_scores.std()

    # Probabilidades para ROC AUC (si el modelo lo soporta)
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)
        try:
            metrics['ROC AUC'] = roc_auc_score(
                y_test, y_proba, multi_class='ovr', average='weighted'
            )
        except ValueError:
            metrics['ROC AUC'] = np.nan

    # Matriz de confusión y reporte
    metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred)
    metrics['classification_report'] = classification_report(
        y_test, y_pred, target_names=['Bajo', 'Medio', 'Alto'], zero_division=0
    )
    metrics['y_pred'] = y_pred

    return metrics


def compare_models(results_dict):
    """
    Recibe un diccionario {nombre_modelo: métricas} y construye
    un DataFrame comparativo con las métricas numéricas principales.
    """
    comparison_data = []
    for name, metrics in results_dict.items():
        row = {
            'Algoritmo': name,
            'Accuracy': metrics['Accuracy'],
            'Precision': metrics['Precision'],
            'Recall': metrics['Recall'],
            'F1-Score': metrics['F1-Score'],
        }
        if 'CV Score (media)' in metrics:
            row['CV Score (media)'] = metrics['CV Score (media)']
            row['CV Score (std)'] = metrics['CV Score (std)']
        if 'ROC AUC' in metrics:
            row['ROC AUC'] = metrics['ROC AUC']
        comparison_data.append(row)

    df = pd.DataFrame(comparison_data).set_index('Algoritmo')
    return df
