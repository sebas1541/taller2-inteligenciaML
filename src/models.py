from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


def train_logistic_regression(X_train, y_train):
    """Regresión Logística multinomial."""
    model = LogisticRegression(
        solver='lbfgs',
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def train_svm(X_train, y_train):
    """Máquina de Vectores de Soporte con kernel RBF."""
    model = SVC(
        kernel='rbf',
        probability=True,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def train_decision_tree(X_train, y_train):
    """Árbol de Decisión."""
    model = DecisionTreeClassifier(
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    """Bosque Aleatorio con 100 estimadores."""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_neural_network(X_train, y_train):
    """Red Neuronal Artificial (Perceptrón Multicapa)."""
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation='relu',
        solver='adam',
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def get_all_models():
    """Retorna un diccionario con nombre → función de entrenamiento."""
    return {
        'Regresión Logística': train_logistic_regression,
        'SVM (RBF)': train_svm,
        'Árbol de Decisión': train_decision_tree,
        'Random Forest': train_random_forest,
        'Red Neuronal (MLP)': train_neural_network,
    }
