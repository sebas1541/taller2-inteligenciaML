# Taller 2 — Comparación de Algoritmos de Machine Learning

**Universidad Pedagógica y Tecnológica de Colombia**  
Facultad de Ingeniería – Escuela de Ingeniería de Sistemas y Computación  
Inteligencia Computacional  

## Descripción

Proyecto que implementa y compara 5 algoritmos de Machine Learning para clasificar el nivel de ingresos diarios de cafeterías (Bajo, Medio, Alto) a partir de variables operativas y de mercadeo.

### Algoritmos evaluados

| # | Algoritmo | Implementación |
|---|-----------|----------------|
| 1 | Regresión Logística | `sklearn.linear_model.LogisticRegression` |
| 2 | Máquinas de Vectores de Soporte | `sklearn.svm.SVC` (kernel RBF) |
| 3 | Árboles de Decisión | `sklearn.tree.DecisionTreeClassifier` |
| 4 | Random Forest | `sklearn.ensemble.RandomForestClassifier` |
| 5 | Redes Neuronales Artificiales | `sklearn.neural_network.MLPClassifier` |

## Estructura del Proyecto

```
├── data/
│   └── coffee_shop_revenue.csv      # Dataset (2,000 registros, 7 variables)
├── src/
│   ├── __init__.py
│   ├── data_preparation.py          # Carga, EDA, discretización, escalamiento, split
│   ├── models.py                    # Definición y entrenamiento de los 5 modelos
│   ├── evaluation.py                # Métricas y tabla comparativa
│   └── visualization.py             # Generación de gráficos
├── results/
│   ├── figures/                     # Gráficos generados (PNG)
│   └── comparison_table.csv         # Tabla comparativa de métricas
├── docs/
│   └── informe.md                   # Informe completo del análisis
├── main.py                          # Pipeline principal (punto de entrada)
├── requirements.txt                 # Dependencias Python
├── .gitignore
└── README.md
```

## Instalación y Ejecución

### Requisitos

- Python 3.8+

### Pasos

```bash
# 1. Clonar el repositorio
git clone <url-del-repositorio>
cd taller2-inteligenciaML

# 2. Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar el pipeline completo
python main.py
```

### Ejecución con Docker (alternativa)

```bash
docker compose up --build
```

Los resultados se montan en `./results/` automáticamente.

### Salida

Al ejecutar `main.py`, el programa:

1. Carga y prepara los datos (discretización del target en 3 clases)
2. Realiza análisis exploratorio de datos
3. Entrena los 5 modelos
4. Evalúa cada modelo con múltiples métricas
5. Genera visualizaciones en `results/figures/`
6. Guarda la tabla comparativa en `results/comparison_table.csv`
7. Imprime los reportes de clasificación y el mejor modelo

## Dataset

**Archivo:** `data/coffee_shop_revenue.csv`

| Variable | Descripción |
|----------|-------------|
| `Number_of_Customers_Per_Day` | Clientes por día |
| `Average_Order_Value` | Valor promedio del pedido ($) |
| `Operating_Hours_Per_Day` | Horas de operación diarias |
| `Number_of_Employees` | Número de empleados |
| `Marketing_Spend_Per_Day` | Gasto diario en marketing ($) |
| `Location_Foot_Traffic` | Tráfico peatonal de la ubicación |
| `Daily_Revenue` | **Target** — Ingresos diarios ($) |

## Informe

El informe completo con la descripción del modelo, los algoritmos, el análisis y los resultados con visualizaciones se encuentra en [`docs/informe.md`](docs/informe.md).
