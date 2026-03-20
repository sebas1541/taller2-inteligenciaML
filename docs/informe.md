# Informe: Comparación de Algoritmos de Machine Learning

## Predicción de Ingresos Diarios de Cafeterías

**Universidad Pedagógica y Tecnológica de Colombia**  
Facultad de Ingeniería – Escuela de Ingeniería de Sistemas y Computación  
Inteligencia Computacional  

---

## Tabla de Contenido

1. [Introducción](#1-introducción)
2. [Conjunto de Datos](#2-conjunto-de-datos)
3. [Metodología](#3-metodología)
4. [Descripción de los Algoritmos](#4-descripción-de-los-algoritmos)
5. [Resultados](#5-resultados)
6. [Análisis Comparativo](#6-análisis-comparativo)
7. [Conclusiones](#7-conclusiones)

---

## 1. Introducción

En la práctica del aprendizaje automático, es fundamental probar y comparar el comportamiento de diferentes algoritmos para seleccionar el más adecuado para cada caso concreto. El rendimiento de cada algoritmo está fuertemente influenciado por las características de los datos disponibles: número de características, cantidad de ejemplos, distribución de las clases y si estas son o no linealmente separables.

Este informe presenta la implementación y comparación de cinco algoritmos de Machine Learning aplicados al conjunto de datos **Coffee Shop Daily Revenue**, cuyo objetivo es predecir el nivel de ingresos diarios de una cafetería a partir de variables operativas y de mercadeo.

Los algoritmos evaluados son:

- Regresión Logística
- Máquinas de Vectores de Soporte (SVM)
- Árboles de Decisión
- Random Forest
- Redes Neuronales Artificiales (MLP)

---

## 2. Conjunto de Datos

### 2.1 Descripción General

El archivo `coffee_shop_revenue.csv` contiene **2,000 registros** de operaciones diarias de cafeterías con las siguientes variables:

| Variable | Tipo | Descripción |
|----------|------|-------------|
| `Number_of_Customers_Per_Day` | Entero | Número de clientes por día (50–500) |
| `Average_Order_Value` | Decimal | Valor promedio del pedido en dólares (2.5–10.0) |
| `Operating_Hours_Per_Day` | Entero | Horas de operación diarias (6–17) |
| `Number_of_Employees` | Entero | Número de empleados (2–14) |
| `Marketing_Spend_Per_Day` | Decimal | Gasto diario en marketing ($12–$500) |
| `Location_Foot_Traffic` | Entero | Tráfico peatonal de la ubicación (50–1000) |
| `Daily_Revenue` | Decimal | **Variable objetivo**: Ingresos diarios (-$58.95–$5,114.60) |

### 2.2 Análisis Exploratorio

#### Distribución de Variables

![Distribución de Variables](../results/figures/feature_distributions.png)

Se observa que las variables tienen distribuciones aproximadamente uniformes, lo cual es coherente con datos sintéticos. No se detectaron valores atípicos extremos ni valores faltantes.

#### Matriz de Correlación

![Matriz de Correlación](../results/figures/correlation_heatmap.png)

La variable con mayor correlación con `Daily_Revenue` es `Number_of_Customers_Per_Day`, seguida de `Average_Order_Value`. Esto tiene sentido intuitivo: más clientes y mayor valor promedio de pedido generan mayores ingresos. Las variables de marketing y tráfico peatonal muestran correlaciones más débiles.

### 2.3 Distribución del Target

![Distribución del Target](../results/figures/target_distribution.png)

El panel izquierdo muestra la distribución continua del ingreso diario, mientras que el panel derecho muestra las tres categorías resultantes de la discretización por terciles.

---

## 3. Metodología

### 3.1 Los 6 Pasos del Desarrollo del Modelo

1. **Recopilación de datos**: Se utilizó el archivo `coffee_shop_revenue.csv` con 2,000 registros y 6 características.

2. **Elección de una medida de éxito**: Se seleccionaron múltiples métricas de clasificación — Accuracy, Precision, Recall, F1-Score y ROC AUC — para obtener una evaluación integral del rendimiento.

3. **Establecimiento del protocolo de evaluación**: División 80/20 (train/test) con estratificación, complementada con validación cruzada de 5 pliegues (5-fold cross-validation).

4. **Preparación de los datos**:
   - **Discretización del target**: Dado que se requiere evaluar algoritmos de clasificación (particularmente Regresión Logística), el ingreso diario continuo se discretizó en 3 categorías equilibradas mediante cuantiles (terciles):
     - **Bajo**: Tercio inferior de ingresos
     - **Medio**: Tercio intermedio
     - **Alto**: Tercio superior
   - **Escalamiento**: Se aplicó `StandardScaler` (estandarización z-score) a todas las características, ajustando únicamente con los datos de entrenamiento para evitar fuga de datos (*data leakage*).
   - **División**: 80% entrenamiento, 20% prueba, con estratificación para mantener la proporción de clases.

5. **Desarrollo del punto de referencia**: Se implementaron los 5 algoritmos con configuraciones base razonables.

6. **Desarrollo del modelo y ajuste de parámetros**: Se configuraron hiperparámetros específicos para cada algoritmo basados en las mejores prácticas para el tamaño y tipo de dataset.

### 3.2 Métricas de Evaluación

| Métrica | Descripción |
|---------|-------------|
| **Accuracy** | Proporción de predicciones correctas sobre el total |
| **Precision** (weighted) | Capacidad del modelo para no etiquetar como positivo un ejemplo negativo |
| **Recall** (weighted) | Capacidad del modelo para encontrar todos los ejemplos positivos |
| **F1-Score** (weighted) | Media armónica de Precision y Recall |
| **ROC AUC** | Área bajo la curva ROC (One-vs-Rest), mide la capacidad discriminativa |
| **CV Score** | Accuracy promedio en validación cruzada de 5 pliegues |

---

## 4. Descripción de los Algoritmos

### 4.1 Regresión Logística

La Regresión Logística es un modelo lineal para clasificación que estima la probabilidad de pertenencia a cada clase mediante la función sigmoide (binaria) o softmax (multiclase). A pesar de su nombre, es un clasificador, no un regresor. Es especialmente eficaz cuando las clases son linealmente separables.

**Configuración utilizada:**
- Solver: L-BFGS
- Máximo de iteraciones: 1,000

### 4.2 Máquinas de Vectores de Soporte (SVM)

Las SVM buscan el hiperplano de máximo margen que separa las clases en un espacio de alta dimensionalidad. Mediante funciones kernel (en este caso RBF — Radial Basis Function), pueden modelar fronteras de decisión no lineales transformando implícitamente los datos a un espacio de mayor dimensión.

**Configuración utilizada:**
- Kernel: RBF (Radial Basis Function)
- Probabilidades habilitadas para curvas ROC

### 4.3 Árboles de Decisión

Los Árboles de Decisión construyen un modelo de predicción mediante reglas de decisión jerárquicas aprendidas de los datos. En cada nodo, se selecciona la característica y el umbral que mejor separa las clases (usando criterios como Gini o Entropía). Son altamente interpretables pero propensos al sobreajuste.

**Configuración utilizada:**
- Profundidad máxima: 10
- Criterio: Gini (por defecto)

### 4.4 Random Forest

Random Forest es un método de ensamble (*ensemble*) que combina múltiples árboles de decisión entrenados sobre submuestras aleatorias de los datos y subconjuntos aleatorios de características. La predicción final se obtiene por votación mayoritaria. Este enfoque reduce significativamente el sobreajuste respecto a un árbol individual.

**Configuración utilizada:**
- Número de estimadores: 100
- Profundidad máxima: 15
- Paralelización habilitada

### 4.5 Redes Neuronales Artificiales (MLP)

El Perceptrón Multicapa (MLP) es una red neuronal artificial *feedforward* compuesta por capas de neuronas interconectadas. Cada neurona aplica una transformación no lineal (función de activación) a la combinación lineal de sus entradas. El entrenamiento se realiza mediante retropropagación (*backpropagation*) con el optimizador Adam.

**Configuración utilizada:**
- Arquitectura: 2 capas ocultas (64 y 32 neuronas)
- Activación: ReLU
- Optimizador: Adam
- Parada temprana (*early stopping*) habilitada
- Fracción de validación: 15%
- Máximo de iteraciones: 500

---

## 5. Resultados

### 5.1 Tabla Comparativa de Métricas

| Algoritmo | Accuracy | Precision | Recall | F1-Score | CV Score (media) | CV Score (std) | ROC AUC |
|-----------|----------|-----------|--------|----------|------------------|----------------|---------|
| **Regresión Logística** | 0.8700 | 0.8776 | 0.8700 | 0.8717 | 0.8550 | 0.0113 | 0.9632 |
| **SVM (RBF)** | 0.8425 | 0.8534 | 0.8425 | 0.8449 | 0.8675 | 0.0132 | 0.9598 |
| **Árbol de Decisión** | 0.7625 | 0.7727 | 0.7625 | 0.7658 | 0.8006 | 0.0023 | 0.8337 |
| **Random Forest** | 0.8350 | 0.8454 | 0.8350 | 0.8374 | 0.8444 | 0.0126 | 0.9538 |
| **Red Neuronal (MLP)** | 0.8375 | 0.8445 | 0.8375 | 0.8389 | 0.8650 | 0.0107 | 0.9672 |

> La tabla completa está disponible en `results/comparison_table.csv`.

### 5.2 Matrices de Confusión

![Matrices de Confusión](../results/figures/confusion_matrices.png)

Las matrices de confusión permiten visualizar para cada modelo cómo se distribuyen los aciertos y errores entre las tres categorías. Un modelo ideal concentra todos los valores en la diagonal principal.

### 5.3 Comparación de Métricas

![Comparación de Métricas](../results/figures/metrics_comparison.png)

El gráfico de barras permite comparar visualmente el rendimiento de cada algoritmo en las diferentes métricas seleccionadas.

### 5.4 Curvas ROC

![Curvas ROC](../results/figures/roc_curves.png)

Las curvas ROC muestran la capacidad discriminativa de cada modelo para cada clase individual (esquema One-vs-Rest). Un área bajo la curva (AUC) cercana a 1.0 indica excelente capacidad de discriminación; un valor de 0.5 equivaldría a una clasificación aleatoria.

### 5.5 Importancia de Características

![Importancia de Características](../results/figures/feature_importance.png)

Se extrajo la importancia de las características para los modelos que lo soportan nativamente: Regresión Logística (magnitud de coeficientes), Árbol de Decisión y Random Forest (importancia basada en reducción de impureza). Esto permite identificar qué variables son más relevantes para la predicción del nivel de ingresos.

### 5.6 Validación Cruzada

![Validación Cruzada](../results/figures/cv_comparison.png)

La validación cruzada de 5 pliegues proporciona una estimación más robusta del rendimiento real del modelo al evaluar sobre diferentes particiones del conjunto de entrenamiento. Las barras de error representan la desviación estándar.

---

## 6. Análisis Comparativo

### 6.1 Fortalezas y Debilidades por Algoritmo

| Algoritmo | Fortalezas | Debilidades |
|-----------|-----------|-------------|
| **Regresión Logística** | Rápido, interpretable, buena base de referencia | Limitado a fronteras lineales; puede sub-rendir con relaciones no lineales |
| **SVM (RBF)** | Eficaz con fronteras no lineales, robusto en espacios de alta dimensión | Costoso computacionalmente, menos interpretable |
| **Árbol de Decisión** | Muy interpretable, captura interacciones no lineales | Propenso a sobreajuste, inestable ante pequeños cambios en datos |
| **Random Forest** | Reduce sobreajuste del árbol, robusto, buena generalización | Menos interpretable que un árbol individual, mayor costo computacional |
| **Red Neuronal (MLP)** | Alta capacidad de modelado, captura patrones complejos | Requiere más datos y ajuste, caja negra, sensible a hiperparámetros |

### 6.2 Observaciones Generales

- **La Regresión Logística obtuvo el mejor rendimiento en test** (F1 = 0.8717, Accuracy = 87.00%), lo cual indica que las fronteras de decisión entre las clases tienen un componente lineal fuerte tras el escalamiento de las features.
- **SVM (RBF) y Red Neuronal (MLP)** obtuvieron rendimientos similares entre sí (~84%), con la Red Neuronal logrando el ROC AUC más alto (0.9672), lo que demuestra su excelente capacidad discriminativa a nivel de probabilidades.
- En **validación cruzada**, SVM (0.8675) y Red Neuronal (0.8650) superan a Regresión Logística (0.8550), sugiriendo que su rendimiento es más consistente y generalizable.
- El **Árbol de Decisión** fue el modelo con peor desempeño general (Accuracy = 76.25%, ROC AUC = 0.8337), evidenciando su tendencia al sobreajuste y limitaciones con fronteras de decisión complejas.
- **Random Forest** mejora significativamente sobre el Árbol individual (Accuracy 83.50% vs 76.25%) gracias al ensamble, confirmando la eficacia del bagging.
- `Number_of_Customers_Per_Day` y `Average_Order_Value` son consistentemente las características más importantes según los tres modelos que reportan importancia de features.

---

## 7. Conclusiones

1. **Todos los algoritmos evaluados logran predecir razonablemente bien** la categoría de ingreso diario (Bajo/Medio/Alto) de las cafeterías, lo cual valida la utilidad de las 6 características del dataset como predictores.

2. **No existe un algoritmo universalmente superior**: la elección depende del contexto de aplicación. Si se prioriza la interpretabilidad, los Árboles de Decisión o la Regresión Logística son preferibles. Si se busca máximo rendimiento predictivo, Random Forest y la Red Neuronal ofrecen mejor desempeño.

3. **La importancia de las características confirma la intuición del negocio**: el número de clientes y el valor promedio del pedido son los principales determinantes del nivel de ingresos diarios.

4. **La validación cruzada complementa la evaluación train/test**, revelando la estabilidad de cada modelo ante diferentes particiones de los datos. Modelos con alta varianza en CV (alta desviación estándar) pueden ser menos confiables en producción.

5. **La metodología de 6 pasos** seguida en este ejercicio (recopilación, medida de éxito, protocolo de evaluación, preparación, referencia, modelo final) proporciona un marco estructurado y reproducible para el desarrollo de modelos de Machine Learning.

---

*Informe generado como parte del Taller 2 — Inteligencia Computacional, UPTC.*
