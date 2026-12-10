from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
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
print(f"Atributos por planta: {X_train.shape[1]}  |  Clases: {y_train.nunique()}\n")


encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_train_cod = encoder.fit_transform(X_train)  # aprende categorías y transforma entrenamiento
X_test_cod = encoder.transform(X_test)        # solo transforma prueba

#
modelos = {
    "SVM": SVC(C=1, gamma=0.1, kernel="rbf", class_weight="balanced", random_state=SEMILLA),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced", random_state=SEMILLA),
    "k-NN": KNeighborsClassifier(n_neighbors=3, weights="uniform"),
}
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
# --------------------------------------------- validacion cruzada
filas = []
cv_resultados = {}  # Diccionario para guardar datos para el gráfico
print("cross validation")
for nombre, modelo in modelos.items():
    scores = cross_val_score(modelo, X_train_cod, y_train, cv=folds, scoring="f1_macro", n_jobs=-1)
    
    media = scores.mean()
    desvio = scores.std()
    
    cv_resultados[nombre] = {"media": media, "desvio": desvio}
    
    print(f"{nombre} -> F1 (CV): {media:.3f} ± {desvio:.3f}")
    
    filas.append({
        "modelo": nombre,
        "f1 (CV)": f"{media:.3f} ± {desvio:.3f}"
    })
comparacion = pd.DataFrame(filas)
print("\nResumen de validación cruzada:")
print(comparacion.to_string(index=False), "\n")

# ---------------- test 
predicciones = {}
print("$$$$ EVALUACIÓN EN CONJUNTO DE PRUEBA $$$$")
for i, (nombre, modelo) in enumerate(modelos.items()):
    modelo.fit(X_train_cod, y_train)

    preds = modelo.predict(X_test_cod)
    predicciones[nombre] = preds

    acc = accuracy_score(y_test, preds)
    rec = recall_score(y_test, preds, average="macro", zero_division=0)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)

    filas[i]["exactitud (prueba)"] = round(acc, 3)
    filas[i]["sensibilidad (prueba)"] = round(rec, 3)
    filas[i]["f1 (prueba)"] = round(f1, 3)
    
    print(f"{nombre} -> Exactitud: {acc:.3f} | Sensibilidad: {rec:.3f} | F1: {f1:.3f}")

comparacion = pd.DataFrame(filas)
comparacion.to_csv(RESULTADOS / "comparacion_modelos.csv", index=False)
print(comparacion[["modelo", "f1 (CV)", "exactitud (prueba)", "sensibilidad (prueba)", "f1 (prueba)"]].to_string(index=False), "\n")


svm = modelos["SVM"]
preds_svm = predicciones["SVM"]

clases_unicas = sorted(y_test.unique())

print("SVM - métricas por enfermedad:")
print(f"{'Enfermedad (Clase)':<35} | {'Precisión':<10} | {'Sensibilidad':<12} | {'F1-score':<8}")
print("-" * 75)

for clase in clases_unicas:
    prec_clase = precision_score(y_test, preds_svm, labels=[clase], average="macro", zero_division=0)
    rec_clase = recall_score(y_test, preds_svm, labels=[clase], average="macro", zero_division=0)
    f1_clase = f1_score(y_test, preds_svm, labels=[clase], average="macro", zero_division=0)
    
    nombre_esp = NOMBRE_ES.get(clase, clase)
    print(f"{nombre_esp:<35} | {prec_clase:<10.3f} | {rec_clase:<12.3f} | {f1_clase:<8.3f}")

print("\n")


# --------------------------------------------------------------- 6. Gráficos
clases = sorted(y_train.unique())
graficos.distribucion_clases(y_train, y_test, NOMBRE_ES, RESULTADOS / "1_distribucion_clases.png")
graficos.comparacion_modelos(cv_resultados, y_test, predicciones, RESULTADOS / "2_comparacion_modelos.png")
graficos.f1_por_clase(y_test, predicciones, NOMBRE_ES, RESULTADOS / "3_f1_por_enfermedad.png")
graficos.matriz_confusion(y_test, predicciones["SVM"], clases, NOMBRE_ES,
                          RESULTADOS / "5_matriz_confusion_svm.png", cerrar=False)

# -------------------------------------------------------- 7.
joblib.dump({"encoder": encoder, "modelo": svm}, RESULTADOS / "modelo_svm.joblib")

if MOSTRAR_VENTANA:
    graficos.plt.show()