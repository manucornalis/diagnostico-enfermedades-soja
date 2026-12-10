# Diagnóstico de enfermedades de la soja con Machine Learning

🇦🇷 **Español** · 🇬🇧 [English below](#english)

Clasificador de **13 enfermedades de la soja** a partir de síntomas observados en la planta y de las condiciones del lote: fecha, lluvias, temperatura, granizo, historial del cultivo, estado de hojas, tallo, semillas y raíces. Usa el dataset **Large Soybean Database** (UCI). Trabajo de Ingeniería en Informática (FICH – UNL).

**Autores:** Manuel Cornalis, Felipe Barotto y Mario Tomás Torres.

## Enfoque

- **Datos categóricos** con valores faltantes (`?`): se codifican con **One-Hot Encoding**, ajustado solo con el conjunto de entrenamiento para evitar *data leakage*.
- Se excluyen las clases con muy pocos ejemplos.
- Comparación de **SVM, Random Forest y k-NN** con validación cruzada estratificada de 5 *folds* y búsqueda de hiperparámetros (`GridSearchCV`).
- **Predicción de un caso nuevo** descrito en lenguaje natural (`predecir.py`), con la traducción de cada atributo al español.

## Resultados (F1 macro)

| Modelo | F1 validación cruzada | F1 prueba |
|---|---|---|
| **SVM** | 0.953 ± 0.016 | **0.955** |
| Random Forest | 0.963 ± 0.017 | 0.953 |
| k-NN | 0.914 ± 0.020 | 0.938 |

Las confusiones que quedan se concentran entre *alternaria*, *brown spot* y *frog-eye leaf spot*, tres manchas foliares con síntomas muy parecidos.

![Comparación de modelos](resultados/2_comparacion_modelos.png)

## Estructura

```
datos.py        Lectura, limpieza, división train/test y diccionarios de atributos en español
entrenar.py     Entrenamiento, comparación de modelos, gráficos y guardado del modelo
predecir.py     Diagnóstico de una planta nueva
graficos.py     Gráficos de resultados
datos/          Dataset UCI (soybean-large)
resultados/     Gráficos, métricas y modelo entrenado
```

## Cómo correrlo

```bash
pip install pandas scikit-learn matplotlib joblib
python entrenar.py
python predecir.py
```

**Datos:** Michalski, R. S. & Chilausky, R. L. — *Large Soybean Database*, UCI Machine Learning Repository.

## Tecnologías

`Python` · `scikit-learn` · `pandas` · `Matplotlib` · `Machine Learning` · `Clasificación`

---

<a id="english"></a>
## 🇬🇧 English

A classifier for **13 soybean diseases** based on field conditions and plant symptoms, using the UCI *Large Soybean Database*. Categorical features with missing values are one-hot encoded (fit on training data only). SVM, Random Forest and k-NN are compared with stratified 5-fold CV and grid search. **Test macro-F1: 0.955 (SVM)**. `predecir.py` diagnoses a new plant described attribute by attribute. Computer Engineering at FICH – UNL.

**Authors:** Manuel Cornalis, Felipe Barotto and Mario Tomás Torres.
