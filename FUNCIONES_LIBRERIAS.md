# Funciones de librerías usadas en el código

Guía de las funciones externas que usan `datos.py`, `entrenar.py` y `predecir.py`:
qué hace cada una y por qué la usamos. Los gráficos
(`graficos.py`) no están incluidos.

## Librerías

| Librería | Para qué la usamos |
| --- | --- |
| `pathlib` (incluida en Python) | Armar rutas de archivos que funcionan en Windows, Mac y Linux |
| `pandas` | Leer los archivos de datos y trabajar con tablas |
| `scikit-learn` (`sklearn`) | Codificación, clasificadores, validación cruzada y métricas |
| `joblib` | Guardar el modelo entrenado en un archivo y volver a cargarlo |
| `numpy` | Cálculo numérico (lo usa pandas por debajo; en estos tres archivos no se llama directo) |

---

## `datos.py`: leer y limpiar los datos

### `Path(__file__).parent / "datos"` (pathlib)
`__file__` es la ruta del propio archivo `.py`, `.parent` es su carpeta, y `/ "datos"` agrega
la subcarpeta. Así el programa encuentra los datos sin importar desde qué carpeta se lo ejecute.

### `pd.read_csv(ruta, header=None, dtype=str, names=[...])` (pandas)
Lee un archivo de texto separado por comas y lo devuelve como una tabla (`DataFrame`).
- `header=None`: el archivo de UCI no tiene una fila de títulos.
- `dtype=str`: lee todo como texto, porque los valores son códigos de categorías (y hay `"?"`), no números para hacer cuentas.
- `names=[...]`: les pone nombre a las 36 columnas (`clase` + los 35 atributos).

### `df[columna].map(función)` (pandas)
Aplica una función a cada valor de una columna. La usamos para traducir los códigos:
`"2"` → `"gt-norm"`, `"?"` → `"?"`.

### `df["clase"].isin(lista)` y `~` (pandas)
`isin` devuelve `True` en cada fila cuya clase está en la lista. El `~` lo invierte.
`df[~df["clase"].isin(CLASES_EXCLUIDAS)]` se queda con las filas que **no** son de las clases excluidas.

### `df.drop_duplicates()` (pandas)
Elimina las filas idénticas (misma clase y mismos 35 atributos) y deja una sola copia.
Evita que la misma planta cuente dos veces.

### `df.reset_index(drop=True)` (pandas)
Al borrar filas, los números de fila quedan salteados (0, 1, 4, 7…). Esta función los vuelve a
numerar desde 0. `drop=True` descarta la numeración vieja en lugar de guardarla como columna.

### `df[ATRIBUTOS]` y `df["clase"]` (pandas)
Seleccionan columnas: la primera devuelve la tabla de 35 atributos (**X**) y la segunda la
columna de enfermedades (**y**).

---

## `entrenar.py`: entrenar, comparar y evaluar

### Preparación

#### `RESULTADOS.mkdir(exist_ok=True)` (pathlib)
Crea la carpeta `resultados`. `exist_ok=True` evita un error si ya existe.

#### `X_ent.shape[1]` y `y_ent.nunique()` (pandas)
`shape` da (filas, columnas); `[1]` es la cantidad de columnas, es decir 35 atributos.
`nunique()` cuenta cuántos valores distintos hay: 15 enfermedades.

### Codificación y modelos

#### `OneHotEncoder(handle_unknown="ignore")` (sklearn.preprocessing)
Convierte cada atributo categórico en varias columnas de 0 y 1, una por valor posible.
Ejemplo: `precip` (`lt-norm`, `norm`, `gt-norm`) pasa a ser 3 columnas; una planta con
`gt-norm` queda `0, 0, 1`. Es necesario porque los clasificadores solo trabajan con números, y
usar 0/1/2 haría creer al modelo que hay un orden o una distancia entre categorías.
`handle_unknown="ignore"`: si al predecir aparece un valor que no vio en entrenamiento, pone
todas sus columnas en 0 en vez de dar error.

#### `make_pipeline(paso1, paso2)` (sklearn.pipeline)
Encadena pasos que se ejecutan siempre en orden y se comportan como un solo modelo: al
entrenar, primero el one-hot y después el clasificador. **Es clave para evitar fuga de datos**:
en la validación cruzada, el one-hot se ajusta solo con los datos de entrenamiento de cada fold.
Los parámetros de cada paso se nombran `paso__parámetro`, por ejemplo `svc__C`.

#### `SVC(kernel="rbf", class_weight="balanced", random_state=42)` (sklearn.svm)
Máquina de vectores de soporte, el clasificador principal.
- `kernel="rbf"`: permite fronteras curvas entre clases, no solo rectas.
- `class_weight="balanced"`: da más peso a las enfermedades con pocas plantas, para que el modelo no las ignore.
- Hiperparámetros que se ajustan: `C` (cuánto se castigan los errores de entrenamiento; alto = se ajusta más a los datos) y `gamma` (qué tan local es la influencia de cada planta; alto = fronteras más curvas).
- Con 15 clases entrena internamente 105 SVM binarios, uno por cada par de enfermedades (esquema "uno contra uno").

#### `RandomForestClassifier(class_weight="balanced", random_state=42)` (sklearn.ensemble)
Bosque aleatorio: entrena muchos árboles de decisión, cada uno con una muestra distinta de
plantas y de atributos, y la predicción es el voto de la mayoría.
- `n_estimators`: cantidad de árboles.
- `max_depth`: cuántas preguntas seguidas puede hacer cada árbol (limitarla reduce el sobreajuste).

#### `KNeighborsClassifier()` (sklearn.neighbors)
k vecinos más cercanos: no "aprende" reglas; guarda las plantas de entrenamiento y, para una
planta nueva, busca las k más parecidas y vota.
- `n_neighbors`: el valor de k.
- `weights`: `"uniform"` (todos los vecinos votan igual) o `"distance"` (los más cercanos pesan más).

### Validación cruzada y búsqueda de hiperparámetros

#### `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (sklearn.model_selection)
Divide el entrenamiento en 5 partes ("folds") para la validación cruzada.
- **Estratificado**: cada parte mantiene la proporción de cada enfermedad.
- `shuffle=True`: mezcla las plantas antes de dividir (en el archivo vienen ordenadas por enfermedad).
- `random_state=42`: fija la mezcla para que el resultado sea siempre el mismo.

#### `GridSearchCV(modelo, grilla, cv=folds, scoring=metricas, refit="f1", n_jobs=-1)` (sklearn.model_selection)
Prueba **todas las combinaciones** de hiperparámetros de la grilla y evalúa cada una con
validación cruzada (entrena con 4 folds y evalúa con el restante, 5 veces).
- `scoring`: las métricas a calcular (exactitud, sensibilidad y F1 macro).
- `refit="f1"`: elige la combinación con mejor F1 y reentrena con todo el entrenamiento.
- `n_jobs=-1`: usa todos los núcleos del procesador para ir más rápido.

Sobre el resultado (`busqueda`) usamos:

| Atributo / método | Qué devuelve |
| --- | --- |
| `busqueda.fit(X_ent, y_ent)` | Ejecuta toda la búsqueda |
| `busqueda.best_estimator_` | El modelo final con la mejor combinación, ya entrenado |
| `busqueda.best_params_` | Esa mejor combinación, por ejemplo `{"svc__C": 1, "svc__gamma": "scale"}` |
| `busqueda.best_index_` | En qué posición de los resultados está la mejor combinación |
| `busqueda.cv_results_` | Tabla con todos los resultados: `mean_test_f1` (promedio) y `std_test_f1` (desvío) de cada combinación |

### Evaluación en prueba

#### `modelo.predict(X_prueba)` (sklearn)
Devuelve la enfermedad predicha para cada planta. Como el modelo es un pipeline, primero aplica
el one-hot y después el clasificador.

#### `classification_report(y_real, y_predicho, output_dict=True, zero_division=0)` (sklearn.metrics)
Calcula precisión, sensibilidad (*recall*) y F1 de cada enfermedad, más los promedios
(`macro avg`, `weighted avg`) y la exactitud (`accuracy`).
- Sin `output_dict` devuelve el texto que se ve en la terminal y en `reporte_svm_prueba.txt`.
- Con `output_dict=True` devuelve un diccionario para sacar números puntuales.
- `zero_division=0`: si una clase nunca fue predicha, su precisión vale 0 en vez de dar una advertencia.

### Guardar resultados

#### `pd.DataFrame(filas)` (pandas)
Arma una tabla a partir de una lista de diccionarios (una fila por modelo).

#### `df.to_string(index=False)` y `df.to_csv(ruta, index=False)` (pandas)
El primero convierte la tabla en texto para imprimirla en la terminal; el segundo la guarda como
`comparacion_modelos.csv`, que se abre con Excel. `index=False` omite la numeración de filas.

#### `ruta.write_text(texto, encoding="utf-8")` (pathlib)
Guarda texto en un archivo. `utf-8` asegura que se vean bien las tildes.

#### `joblib.dump(modelo, ruta)` (joblib)
Guarda el modelo entrenado (pipeline completo: one-hot + SVM) en `modelo_svm.joblib`, para usarlo
después sin volver a entrenar.

---

## `predecir.py`: clasificar una planta nueva

#### `joblib.load(ruta)` (joblib)
Carga el modelo guardado por `entrenar.py`. Queda listo para predecir.

#### `pd.DataFrame([fila])` (pandas)
Convierte el diccionario `CASO` en una tabla de una sola fila, con el mismo formato que los datos
de entrenamiento. Los modelos de scikit-learn siempre reciben tablas, aunque sea una planta.

#### `modelo.decision_function(X)` (sklearn, SVC)
Devuelve un **puntaje por cada enfermedad**. En el SVM de varias clases, el puntaje redondeado
es la cantidad de duelos "uno contra uno" que ganó esa enfermedad (de 14 posibles), más un
pequeño desempate. Sirve para ordenar las clases; **no es una probabilidad**.

#### `modelo.classes_` (sklearn)
La lista de enfermedades en el mismo orden que los puntajes de `decision_function`.

#### `pd.Series(valores, index=...).sort_values(ascending=False)` (pandas)
Arma una lista de puntajes con el nombre de cada enfermedad y la ordena de mayor a menor.

#### `.head(n)` y `.items()` (pandas)
`head(3)` se queda con las 3 primeras (las mejor puntuadas); `items()` las recorre como pares
(enfermedad, puntaje).

#### `.iloc[0].to_dict()` (pandas)
`iloc[0]` toma la primera fila de la tabla; `to_dict()` la convierte de nuevo en diccionario.
Se usa para pasarle el caso al gráfico de síntomas.

#### `raise ValueError(...)` (Python)
No es de una librería: detiene el programa con un mensaje claro cuando un valor de `CASO` está
mal escrito, y muestra los valores permitidos.

---

## Resumen: qué hace cada librería en el flujo

```
datos.py      pandas: read_csv → map → isin → drop_duplicates → reset_index
                 │
entrenar.py   sklearn: OneHotEncoder + SVC / RandomForest / KNeighbors  (make_pipeline)
                       StratifiedKFold + GridSearchCV  → best_estimator_
                       predict → classification_report
              pandas: DataFrame → to_csv          joblib: dump
                 │
predecir.py   joblib: load → sklearn: decision_function → pandas: Series.sort_values
```
