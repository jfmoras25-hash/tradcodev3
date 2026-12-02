"""Ajuste local de Random Forest para el puerto de pruebas 8011."""
import argparse
import csv
import hashlib
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from ml.legado_rf.evaluar import ReconocedorLegado
from ml.scripts.entrenar_rf import VERSION_SKLEARN, leer_dataset, medir
from ml.scripts.preparar_dataset_rf import destino_nuevo, escribir_json, ruta_proyecto

CLASES = tuple("ABCDEFIKLMNOPQRT")
SEMILLA = 42


def entrenar_local(dataset: Path, salida: Path, *, incluir_gestos=False):
    if sklearn.__version__ != VERSION_SKLEARN:
        raise ValueError(f"Se requiere scikit-learn {VERSION_SKLEARN}.")
    fuente = ruta_proyecto(dataset)
    destino = destino_nuevo(salida)
    clases = (*CLASES, "BIEN", "MAL") if incluir_gestos else CLASES
    x, y, grupos, origenes, _, sha_dataset = leer_dataset(fuente, clases)
    with fuente.open(encoding="utf-8-sig", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    if set(y) != set(clases) or len(filas) != len(y):
        raise ValueError("El dataset debe contener las clases previstas y ninguna otra.")

    # Se reservan las tomas más recientes de cada sesión. El histórico carece de fecha.
    por_serie = defaultdict(list)
    for i, fila in enumerate(filas):
        por_serie[(fila["etiqueta"], fila["origen"], fila["participante"], fila["sesion"])].append(i)
    rng = np.random.default_rng(SEMILLA)
    prueba = []
    for (_, origen, _, _), indices in por_serie.items():
        if len(indices) < 4:
            continue
        if origen == "historico":
            rng.shuffle(indices)
        else:
            indices.sort(key=lambda i: (filas[i]["fecha"], filas[i]["archivo"], filas[i]["muestra"]))
        prueba.extend(indices[-max(1, len(indices) // 4):])
    entrenamiento = np.setdiff1d(np.arange(len(y)), prueba)
    if set(y[prueba]) != set(clases) or set(y[entrenamiento]) != set(clases):
        raise ValueError("Hace falta una reserva y ejemplos de entrenamiento de cada etiqueta.")

    bosque = RandomForestClassifier(
        n_estimators=120, class_weight="balanced_subsample", random_state=SEMILLA, n_jobs=2,
    ).fit(x[entrenamiento], y[entrenamiento])
    serializado = pickle.dumps(bosque, protocol=pickle.HIGHEST_PROTOCOL)
    probabilidades = bosque.predict_proba(x[prueba])
    predicciones = bosque.classes_[probabilidades.argmax(axis=1)]
    metricas, matriz = medir(y[prueba], predicciones, clases)
    referencia, _ = medir(y[prueba], ReconocedorLegado().bosque.predict(x[prueba]), clases)

    informe = {
        "dataset": fuente.name,
        "sha256_dataset": sha_dataset,
        "sha256_modelo": hashlib.sha256(serializado).hexdigest(),
        "scikit_learn": sklearn.__version__,
        "caracteristicas": bosque.n_features_in_,
        "clases_modelo": list(bosque.classes_),
        "semilla": SEMILLA,
        "parametros": bosque.get_params(),
        "muestras_entrenamiento": dict(Counter(y[entrenamiento])),
        "muestras_prueba": dict(Counter(y[prueba])),
        "muestras_por_origen": dict(Counter(origenes)),
        "participantes_identificados": len(set(grupos) - {""}),
        "evaluacion_independiente_por_participante": False,
        "division": "Último cuarto de cada serie nueva y reserva aleatoria por clase del histórico.",
        "metricas": metricas,
        "metricas_bosque_anterior": referencia,
        "confusion": matriz,
    }
    destino.mkdir(parents=True, exist_ok=False)
    (destino / "modelo_senas.pkl").write_bytes(serializado)
    escribir_json(destino / "informe_entrenamiento.json", informe)
    escribir_json(destino / "prueba_local.json", [
        {"etiqueta": str(y[i]), "archivo": filas[i]["archivo"],
         "muestra": filas[i]["muestra"], "cuadro": filas[i]["cuadro"],
         "p": float(probabilidades[j].max()), "prediccion": str(predicciones[j])}
        for j, i in enumerate(prueba)
    ])
    return informe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--incluir-gestos", action="store_true")
    args = parser.parse_args()
    informe = entrenar_local(args.dataset, args.salida, incluir_gestos=args.incluir_gestos)
    print("Entrenamiento:", informe["muestras_entrenamiento"])
    print("Prueba:", informe["muestras_prueba"])
    print("Accuracy:", informe["metricas"]["accuracy"])
    print("F1 macro:", informe["metricas"]["f1_macro"])


if __name__ == "__main__":
    main()
