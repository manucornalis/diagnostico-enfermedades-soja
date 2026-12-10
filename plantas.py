"""Entrena modelos para clasificar enfermedades de la soja y predice una planta nueva.

Uso:  python plantas.py
Necesita datos.py (cargar_datos, ATRIBUTOS, NOMBRE_ES).
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC

from datos import ATRIBUTOS, NOMBRE_ES, cargar_datos

SEMILLA = 67

# ------------------------------------------------------------- datos
(X_train, y_train), (X_test, y_test) = cargar_datos()

# Pasamos los atributos (texto) a columnas de 0 y 1
encoder = OneHotEncoder(handle_unknown="ignore")
X_train_cod = encoder.fit_transform(X_train)   # aprende y transforma
X_test_cod = encoder.transform(X_test)         # solo transforma

# ------------------------------------------------------------- modelos
candidatos = {
    "SVM": (SVC(class_weight="balanced", random_state=SEMILLA),
            {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1]}),
    "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=SEMILLA),
                      {"n_estimators": [100, 300], "max_depth": [None, 10]}),
    "k-NN": (KNeighborsClassifier(),
             {"n_neighbors": [1, 3, 5, 7, 9], "weights": ["uniform", "distance"]}),
}

mejores = {}
for nombre, (modelo, grilla) in candidatos.items():
    # busca los mejores hiperparámetros con validación cruzada de 5 folds
    busqueda = GridSearchCV(modelo, grilla, cv=5, scoring="f1_macro")
    busqueda.fit(X_train_cod, y_train)
    mejores[nombre] = busqueda.best_estimator_

    pred = busqueda.predict(X_test_cod)
    reporte = classification_report(y_test, pred, output_dict=True, zero_division=0)
    print(f"{nombre}")
    print(f"  hiperparámetros: {busqueda.best_params_}")
    print(f"  F1 en validación cruzada: {busqueda.best_score_:.3f}")
    print(f"  exactitud en prueba:      {reporte['accuracy']:.3f}")
    print(f"  F1 en prueba:             {reporte['macro avg']['f1-score']:.3f}\n")

svm = mejores["SVM"]
print("SVM - métricas por clase en el conjunto de prueba:")
print(classification_report(y_test, svm.predict(X_test_cod), zero_division=0))

# ------------------------------------------------------------- predicción
# Planta real de soybean-large.test. Según el dataset: frog-eye-leaf-spot.
# Los atributos que no estén acá se completan con "?" (desconocido).
CASO = {
    "date": "august", "plant-stand": "lt-normal", "precip": "gt-norm", "temp": "norm",
    "hail": "yes", "crop-hist": "same-lst-sev-yrs", "area-damaged": "scattered",
    "severity": "pot-severe", "seed-tmt": "none", "germination": "lt-80%",
    "plant-growth": "norm",
    "leaves": "abnorm", "leafspots-halo": "no-yellow-halos", "leafspots-marg": "w-s-marg",
    "leafspot-size": "gt-1/8", "leaf-shread": "absent", "leaf-malf": "absent",
    "leaf-mild": "absent",
    "stem": "abnorm", "lodging": "yes", "stem-cankers": "above-sec-nde",
    "canker-lesion": "dk-brown-blk", "fruiting-bodies": "absent",
    "external-decay": "firm-and-dry", "mycelium": "absent", "int-discolor": "none",
    "sclerotia": "absent",
    "fruit-pods": "diseased", "fruit-spots": "colored", "seed": "norm",
    "mold-growth": "absent", "seed-discolor": "absent", "seed-size": "norm",
    "shriveling": "absent", "roots": "norm",
}

planta = pd.DataFrame([{a: CASO.get(a, "?") for a in ATRIBUTOS}])
puntajes = pd.Series(svm.decision_function(encoder.transform(planta))[0],
                     index=svm.classes_).sort_values(ascending=False)

print("Predicción para la planta nueva (3 clases mejor puntuadas por el SVM):")
for posicion, (clase, p) in enumerate(puntajes.head(3).items(), start=1):
    print(f"  {posicion}. {NOMBRE_ES[clase]:<45s} puntaje {p:6.2f}")
print("\nAviso: resultado experimental, no es un diagnóstico agronómico.")
