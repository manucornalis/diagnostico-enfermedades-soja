from pathlib import Path

import joblib
import pandas as pd

import graficos
from datos import ATRIBUTOS, NOMBRE_ES, VALORES_VALIDOS, cargar_datos, describir

MOSTRAR_VENTANA = True  
CARPETA = Path(__file__).parent / "resultados"

CASO = {
    # condiciones del lote y de la campaña
    "date": "august",               # mes de la observación
    "plant-stand": "lt-normal",     # densidad de plantas menor a la normal
    "precip": "gt-norm",            # lluvias por encima de lo normal
    "temp": "norm",                 # temperatura normal
    "hail": "yes",                  # hubo granizo
    "crop-hist": "same-lst-sev-yrs",  # soja en el mismo lote varios años
    "area-damaged": "scattered",    # daño disperso en el lote
    "severity": "pot-severe",       # potencialmente severo
    "seed-tmt": "none",             # semilla sin tratar
    "germination": "lt-80%",       # germinación menor al 80 %
    "plant-growth": "norm",
    # hojas
    "leaves": "abnorm",             # hojas con síntomas
    "leafspots-halo": "no-yellow-halos",  # manchas SIN halo amarillo
    "leafspots-marg": "w-s-marg",   # manchas con margen acuoso
    "leafspot-size": "gt-1/8",      # manchas de más de 1/8 de pulgada (~3 mm)
    "leaf-shread": "absent",
    "leaf-malf": "absent",
    "leaf-mild": "absent",          # sin moho visible
    # tallo
    "stem": "abnorm",
    "lodging": "yes",               # plantas volcadas
    "stem-cankers": "above-sec-nde",
    "canker-lesion": "dk-brown-blk",  # lesión marrón oscura a negra
    "fruiting-bodies": "absent",
    "external-decay": "firm-and-dry",
    "mycelium": "absent",
    "int-discolor": "none",
    "sclerotia": "absent",
    # vainas, semillas y raíz
    "fruit-pods": "diseased",
    "fruit-spots": "colored",
    "seed": "norm",
    "mold-growth": "absent",
    "seed-discolor": "absent",
    "seed-size": "norm",
    "shriveling": "absent",
    "roots": "norm",
}


def validar(caso):
    fila = {}
    for atributo in ATRIBUTOS:
        valor = caso.get(atributo, "?")
        if valor not in VALORES_VALIDOS[atributo]:
            raise ValueError(f'"{valor}" no es válido para "{atributo}". '
                             f"Opciones: {VALORES_VALIDOS[atributo]}")
        fila[atributo] = valor
    return pd.DataFrame([fila])


def puntajes(caso, encoder, modelo):

    df_caso = validar(caso)
    X_cod = encoder.transform(df_caso)
  
    valores = modelo.decision_function(X_cod)[0]
    return pd.Series(valores, index=modelo.classes_).sort_values(ascending=False)


def clasificar(caso, encoder, modelo, n=3):

    return list(puntajes(caso, encoder, modelo).head(n).items())


if __name__ == "__main__":
    # entrenar.py guarda un diccionario con el codificador y el SVM
    guardado = joblib.load(CARPETA / "modelo_svm.joblib")
    encoder, modelo = guardado["encoder"], guardado["modelo"]
    
    ranking = clasificar(CASO, encoder, modelo)

    clase, _ = ranking[0]
    print(f"\nCultivo: soja\nClase predicha: {NOMBRE_ES[clase]}  ({clase})\n")
    print("Clases mejor puntuadas por el SVM (duelos ganados de 14, uno contra uno):")
    for posicion, (c, p) in enumerate(ranking, start=1):
        print(f"  {posicion}. {NOMBRE_ES[c]:<45s} {round(p):2d} duelos  (puntaje {p:6.2f})")

    # Gráfico: síntomas de esta planta frente a las dos enfermedades finalistas
    (X_ent, y_ent), _ = cargar_datos()
    segunda, _ = ranking[1]
    graficos.comparacion_sintomas(validar(CASO).iloc[0].to_dict(), X_ent, y_ent, clase, segunda,
                                  NOMBRE_ES, describir, CARPETA / "prediccion_caso.png")
    print(f"\nGráfico guardado en: {CARPETA / 'prediccion_caso.png'}")
    if MOSTRAR_VENTANA:
        graficos.plt.show()