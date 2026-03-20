import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize

FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

CLASS_NAMES = ['Bajo', 'Medio', 'Alto']


def _savefig(fig, name):
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> Figura guardada: results/figures/{name}")


# ── EDA ──────────────────────────────────────────────────────────────────────

def plot_feature_distributions(df):
    """Histogramas de todas las variables numéricas."""
    numeric_cols = df.select_dtypes(include='number').columns
    n = len(numeric_cols)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(16, 8))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        axes[i].hist(df[col], bins=30, color='steelblue', edgecolor='white', alpha=0.8)
        axes[i].set_title(col, fontsize=10)
        axes[i].set_ylabel('Frecuencia')
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle('Distribución de Variables', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _savefig(fig, 'feature_distributions.png')


def plot_correlation_heatmap(df):
    """Mapa de calor de la matriz de correlación."""
    corr = df.select_dtypes(include='number').corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title('Matriz de Correlación', fontsize=14, fontweight='bold')
    _savefig(fig, 'correlation_heatmap.png')


def plot_target_distribution(df, bin_edges):
    """Distribución del target original y discretizado."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Revenue continuo
    axes[0].hist(df['Daily_Revenue'], bins=30, color='steelblue', edgecolor='white', alpha=0.8)
    for edge in bin_edges[1:-1]:
        axes[0].axvline(edge, color='red', linestyle='--', linewidth=1.5, label=f'Corte: {edge:.0f}')
    axes[0].set_title('Daily Revenue (continuo)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Ingresos Diarios ($)')
    axes[0].set_ylabel('Frecuencia')
    axes[0].legend()

    # Categorías discretizadas
    if 'Revenue_Category' in df.columns:
        counts = df['Revenue_Category'].value_counts().reindex(CLASS_NAMES)
        colors = ['#e74c3c', '#f39c12', '#27ae60']
        axes[1].bar(counts.index, counts.values, color=colors, edgecolor='white')
        axes[1].set_title('Categorías de Revenue (discretizado)', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Categoría')
        axes[1].set_ylabel('Cantidad')

    fig.tight_layout()
    _savefig(fig, 'target_distribution.png')


# ── CONFUSION MATRICES ──────────────────────────────────────────────────────

def plot_confusion_matrices(results_dict):
    """Matrices de confusión para todos los modelos en una sola figura."""
    n = len(results_dict)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, (name, metrics) in zip(axes, results_dict.items()):
        cm = metrics['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.set_xlabel('Predicción')
        ax.set_ylabel('Real')

    fig.suptitle('Matrices de Confusión', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _savefig(fig, 'confusion_matrices.png')


# ── METRICS COMPARISON BAR CHART ─────────────────────────────────────────────

def plot_metrics_comparison(comparison_df):
    """Gráfico de barras comparando métricas entre algoritmos."""
    plot_cols = [c for c in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']
                 if c in comparison_df.columns]
    df_plot = comparison_df[plot_cols]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df_plot.index))
    width = 0.15
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']

    for i, col in enumerate(plot_cols):
        offset = (i - len(plot_cols) / 2 + 0.5) * width
        bars = ax.bar(x + offset, df_plot[col], width, label=col, color=colors[i], edgecolor='white')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.005,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(df_plot.index, rotation=15, ha='right')
    ax.set_ylabel('Puntuación')
    ax.set_title('Comparación de Métricas por Algoritmo', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.12)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    _savefig(fig, 'metrics_comparison.png')


# ── ROC CURVES ───────────────────────────────────────────────────────────────

def plot_roc_curves(models_dict, X_test, y_test):
    """Curvas ROC (One-vs-Rest) para todos los modelos."""
    n_classes = len(CLASS_NAMES)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

    fig, axes = plt.subplots(1, n_classes, figsize=(6 * n_classes, 5))
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']

    for class_idx in range(n_classes):
        ax = axes[class_idx]
        for i, (name, model) in enumerate(models_dict.items()):
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test)
                fpr, tpr, _ = roc_curve(y_test_bin[:, class_idx], y_proba[:, class_idx])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=colors[i], lw=2,
                        label=f'{name} (AUC={roc_auc:.2f})')

        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
        ax.set_xlabel('Tasa de Falsos Positivos')
        ax.set_ylabel('Tasa de Verdaderos Positivos')
        ax.set_title(f'ROC — Clase: {CLASS_NAMES[class_idx]}', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8, loc='lower right')
        ax.grid(alpha=0.3)

    fig.suptitle('Curvas ROC (One-vs-Rest)', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _savefig(fig, 'roc_curves.png')


# ── FEATURE IMPORTANCE ───────────────────────────────────────────────────────

def plot_feature_importance(models_dict, feature_names):
    """Importancia de features para modelos que lo soporten."""
    importances = {}

    for name, model in models_dict.items():
        if hasattr(model, 'feature_importances_'):
            importances[name] = model.feature_importances_
        elif hasattr(model, 'coef_'):
            # Para Logistic Regression: promedio absoluto de coeficientes entre clases
            importances[name] = np.mean(np.abs(model.coef_), axis=0)

    if not importances:
        return

    n = len(importances)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
    for i, (ax, (name, imp)) in enumerate(zip(axes, importances.items())):
        sorted_idx = np.argsort(imp)
        ax.barh(np.array(feature_names)[sorted_idx], imp[sorted_idx],
                color=colors[i % len(colors)], edgecolor='white')
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.set_xlabel('Importancia')

    fig.suptitle('Importancia de Características', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _savefig(fig, 'feature_importance.png')


# ── CV BOXPLOT ───────────────────────────────────────────────────────────────

def plot_cv_comparison(comparison_df):
    """Gráfico de barras con desviación estándar del cross-validation."""
    if 'CV Score (media)' not in comparison_df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    means = comparison_df['CV Score (media)']
    stds = comparison_df['CV Score (std)']
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']

    bars = ax.bar(means.index, means.values, yerr=stds.values,
                  color=colors[:len(means)], edgecolor='white', capsize=5)

    for bar, mean in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                f'{mean:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_ylabel('Accuracy (Cross-Validation)')
    ax.set_title('Cross-Validation (5-Fold) — Media ± Desviación Estándar',
                 fontsize=13, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=15, ha='right')
    fig.tight_layout()
    _savefig(fig, 'cv_comparison.png')
