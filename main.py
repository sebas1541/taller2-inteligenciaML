#!/usr/bin/env python3
"""
Taller 2 — Inteligencia Computacional
Universidad Pedagógica y Tecnológica de Colombia

Pipeline principal: Comparación de 5 algoritmos de Machine Learning
sobre el dataset de ingresos diarios de cafeterías.

Algoritmos:
  1. Regresión Logística
  2. Máquinas de Vectores de Soporte (SVM)
  3. Árboles de Decisión
  4. Random Forest
  5. Redes Neuronales Artificiales (MLP)

Uso:
  python main.py
"""

import os
import sys
import warnings

warnings.filterwarnings('ignore')

# Agregar directorio raíz al path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_preparation import prepare_data, exploratory_analysis, load_data
from src.models import get_all_models
from src.evaluation import evaluate_model, compare_models
from src.visualization import (
    plot_feature_distributions,
    plot_correlation_heatmap,
    plot_target_distribution,
    plot_confusion_matrices,
    plot_metrics_comparison,
    plot_roc_curves,
    plot_feature_importance,
    plot_cv_comparison,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def main():
    print("=" * 60)
    print("  TALLER 2 — Comparación de Algoritmos de ML")
    print("  Dataset: Coffee Shop Daily Revenue")
    print("=" * 60)

    # ── 1. Preparación de datos ──────────────────────────────────
    print("\n[1/6] Preparando datos...")
    X_train, X_test, y_train, y_test, scaler, feature_names, bin_edges, labels, df = prepare_data()
    print(f"  - Registros totales: {len(df)}")
    print(f"  - Features: {feature_names}")
    print(f"  - Clases: {labels}")
    print(f"  - Fronteras de discretización: {bin_edges}")
    print(f"  - Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # ── 2. Análisis Exploratorio ─────────────────────────────────
    print("\n[2/6] Análisis exploratorio de datos...")
    df_raw = load_data()
    stats, correlation, missing = exploratory_analysis(df_raw)
    print(f"  - Valores faltantes: {missing.sum()}")
    print("\n  Estadísticas descriptivas:")
    print(stats.to_string())

    # ── 3. Visualizaciones EDA ───────────────────────────────────
    print("\n[3/6] Generando visualizaciones EDA...")
    plot_feature_distributions(df_raw)
    plot_correlation_heatmap(df_raw)
    plot_target_distribution(df, bin_edges)

    # ── 4. Entrenamiento de modelos ──────────────────────────────
    print("\n[4/6] Entrenando modelos...")
    model_functions = get_all_models()
    trained_models = {}
    results = {}

    for name, train_fn in model_functions.items():
        print(f"\n  >>> {name}")
        model = train_fn(X_train, y_train)
        trained_models[name] = model

        metrics = evaluate_model(model, X_test, y_test, X_train, y_train)
        results[name] = metrics

        print(f"      Accuracy:  {metrics['Accuracy']:.4f}")
        print(f"      F1-Score:  {metrics['F1-Score']:.4f}")
        if 'ROC AUC' in metrics:
            print(f"      ROC AUC:   {metrics['ROC AUC']:.4f}")
        if 'CV Score (media)' in metrics:
            print(f"      CV Score:  {metrics['CV Score (media)']:.4f} ± {metrics['CV Score (std)']:.4f}")

    # ── 5. Tabla comparativa ─────────────────────────────────────
    print("\n[5/6] Generando tabla comparativa...")
    comparison_df = compare_models(results)

    print("\n" + "=" * 60)
    print("  TABLA COMPARATIVA DE MÉTRICAS")
    print("=" * 60)
    print(comparison_df.round(4).to_string())
    print()

    # Guardar tabla en CSV
    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, 'comparison_table.csv')
    comparison_df.round(4).to_csv(csv_path)
    print(f"  -> Tabla guardada: {csv_path}")

    # ── 6. Visualizaciones de resultados ─────────────────────────
    print("\n[6/6] Generando visualizaciones de resultados...")
    plot_confusion_matrices(results)
    plot_metrics_comparison(comparison_df)
    plot_roc_curves(trained_models, X_test, y_test)
    plot_feature_importance(trained_models, feature_names)
    plot_cv_comparison(comparison_df)

    # ── Reportes por modelo ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("  REPORTES DE CLASIFICACIÓN POR MODELO")
    print("=" * 60)
    for name, metrics in results.items():
        print(f"\n{'─' * 40}")
        print(f"  {name}")
        print(f"{'─' * 40}")
        print(metrics['classification_report'])

    # ── Mejor modelo ─────────────────────────────────────────────
    best_model = comparison_df['F1-Score'].idxmax()
    best_f1 = comparison_df.loc[best_model, 'F1-Score']
    print(f"\n{'=' * 60}")
    print(f"  MEJOR MODELO: {best_model} (F1-Score: {best_f1:.4f})")
    print(f"{'=' * 60}")
    print("\n¡Pipeline completado exitosamente!")


if __name__ == '__main__':
    main()
