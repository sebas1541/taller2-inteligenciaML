import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath=None):
    """Carga el dataset de ingresos de cafeterías."""
    if filepath is None:
        filepath = os.path.join(os.path.dirname(__file__), '..', 'data', 'coffee_shop_revenue.csv')
    df = pd.read_csv(filepath)
    return df


def exploratory_analysis(df):
    """Retorna estadísticas descriptivas y la matriz de correlación."""
    stats = df.describe()
    correlation = df.corr()
    missing = df.isnull().sum()
    return stats, correlation, missing


def discretize_target(df, target_col='Daily_Revenue', n_classes=3):
    """
    Discretiza la variable objetivo continua en n_classes categorías
    usando cuantiles (terciles por defecto): Bajo, Medio, Alto.
    Retorna el DataFrame con columna 'Revenue_Category' añadida y las fronteras de los bins.
    """
    labels = ['Bajo', 'Medio', 'Alto']
    df = df.copy()
    df['Revenue_Category'], bin_edges = pd.qcut(
        df[target_col], q=n_classes, labels=labels, retbins=True
    )
    # Codificación numérica: Bajo=0, Medio=1, Alto=2
    label_map = {label: i for i, label in enumerate(labels)}
    df['Target'] = df['Revenue_Category'].map(label_map)
    return df, bin_edges, labels


def prepare_data(filepath=None, test_size=0.2, random_state=42):
    """
    Pipeline completa de preparación de datos:
    1. Carga el CSV
    2. Discretiza el target en 3 clases
    3. Escala las features con StandardScaler
    4. Divide en train/test con estratificación

    Retorna: X_train, X_test, y_train, y_test, scaler, feature_names, bin_edges, labels, df
    """
    df = load_data(filepath)

    feature_names = [col for col in df.columns if col != 'Daily_Revenue']

    df, bin_edges, labels = discretize_target(df)

    X = df[feature_names].values
    y = df['Target'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler, feature_names, bin_edges, labels, df
