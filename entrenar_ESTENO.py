
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC

import graficos
from datos import NOMBRE_ES, cargar_datos

SEMILLA = 67  
MOSTRAR_VENTANA = True  
RESULTADOS = Path(__file__).parent / "resultados"
RESULTADOS.mkdir(exist_ok=True)


(X_train, y_train), (X_test, y_test) = cargar_datos()
print(f"atributo x planta: {X_train.shape[1]}  |  clases: {y_train.nunique()}\n")



encoder = OneHotEncoder(handle_unknown="ignore") ##instanciamos el encoder de imagen a matriz de binarios 


X_train_cod = encoder.fit_transform(X_train) ## aca aprende y transforma

X_test_cod = encoder.transform(X_test) ##aca solo transforma 


# ------------------------------------------------------------- modelos
candidatos = {
    "SVM": (
        SVC(kernel="rbf", class_weight="balanced", random_state=SEMILLA),
        {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1]},
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=SEMILLA),
        {"n_estimators": [100, 300], "max_depth": [None, 10]},
    ),
    "k-NN": (
        KNeighborsClassifier(),
        {"n_neighbors": [1, 3, 5, 7, 9], "weights": ["uniform", "distance"]},
    ),
}

metricas = {"exactitud": "accuracy",
            "sensibilidad": "recall_macro",   # promedio de la sensibilidad de cada clase
            "f1": "f1_macro"}                 # promedio del F1 de cada clase
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)


# --------------------------------------------- validación cruzada (k = 5)
filas, mejores, busquedas = [], {}, {}
for nombre, (modelo, grilla) in candidatos.items():
    busqueda = GridSearchCV(modelo, grilla, cv=folds, scoring=metricas, refit="f1", n_jobs=-1)
    
    # Entrenamos con los datos ya codificados
    busqueda.fit(X_train_cod, y_train)
    mejores[nombre] = busqueda.best_estimator_
    busquedas[nombre] = busqueda
    i = busqueda.best_index_
    r = busqueda.cv_results_
    filas.append({
        "modelo": nombre,
        **{f"{m} (CV)": f"{r[f'mean_test_{m}'][i]:.3f} ± {r[f'std_test_{m}'][i]:.3f}" for m in metricas},
        "mejores hiperparámetros": {k: v for k, v in busqueda.best_params_.items()},
    })

comparacion = pd.DataFrame(filas)
print("Validación cruzada de 5 folds sobre el conjunto de entrenamiento (media ± desvío):")
print(comparacion.to_string(index=False), "\n")


# ------------------------------------- evaluación final en el conjunto de prueba
# Predecimos usando X_test_cod
predicciones = {}
print("$$$$ EVALUACIÓN EN TEST $$$")
for i, (nombre, modelo) in enumerate(mejores.items()):
   
    preds = modelo.predict(X_test_cod)
    predicciones[nombre] = preds
    
    # Calculamos métricas explícitas
    acc = accuracy_score(y_test, preds)
    rec = recall_score(y_test, preds, average="macro", zero_division=0)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    
    # Guardamos en la tabla
    filas[i]["exactitud (prueba)"] = round(acc, 3)
    filas[i]["sensibilidad (prueba)"] = round(rec, 3)
    filas[i]["f1 (prueba)"] = round(f1, 3)
    
    print(f"{nombre} -> Exactitud: {acc:.3f} | Sensibilidad: {rec:.3f} | F1: {f1:.3f}")
    
    
comparacion = pd.DataFrame(filas)
comparacion.to_csv(RESULTADOS / "comparacion_modelos.csv", index=False)
print("\nTabla comparativa guardada:")
print(comparacion[["modelo", "exactitud (prueba)", "sensibilidad (prueba)", "f1 (prueba)"]].to_string(index=False), "\n")

svm = mejores["SVM"]
reporte_txt = classification_report(y_test, predicciones["SVM"], zero_division=0)
(RESULTADOS / "reporte_svm_prueba.txt").write_text(reporte_txt, encoding="utf-8")
print("SVM - métricas por clase en el conjunto de prueba:")
print(reporte_txt)


# --------------------------------------------------------------- gráficos
clases = sorted(y_train.unique())
graficos.distribucion_clases(y_train, y_test, NOMBRE_ES, RESULTADOS / "1_distribucion_clases.png")
graficos.comparacion_modelos(busquedas, y_test, predicciones, RESULTADOS / "2_comparacion_modelos.png")
graficos.f1_por_clase(y_test, predicciones, NOMBRE_ES, RESULTADOS / "3_f1_por_enfermedad.png")
graficos.ajuste_hiperparametros(busquedas, RESULTADOS / "4_ajuste_hiperparametros.png")
graficos.matriz_confusion(y_test, predicciones["SVM"], clases, NOMBRE_ES,
                          RESULTADOS / "5_matriz_confusion_svm.png", cerrar=False)


# -------------------------------------------------------- guardar el modelo
# Guardamos un diccionario con el codificador y el modelo para poder procesar datos nuevos
joblib.dump({"encoder": encoder, "modelo": svm}, RESULTADOS / "modelo_svm.joblib")
print(f"Modelo, tabla comparativa, reporte y 5 gráficos guardados en: {RESULTADOS}")

if MOSTRAR_VENTANA:
    print("Abriendo la matriz de confusión (cierren la ventana para terminar)...")
    graficos.plt.show()