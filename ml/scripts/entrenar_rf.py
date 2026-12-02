"""Entrena un Random Forest candidato sin activar ni sustituir ningún modelo."""

import argparse
import csv
import hashlib
import io
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

from ml.legado_rf.evaluar import ReconocedorLegado, SHA256_MODELO
from ml.scripts.preparar_dataset_rf import (
    CARACTERISTICAS, METADATOS, RAIZ, clases_autorizadas, destino_nuevo,
    escribir_json, etiqueta_letra, grupo_participante, huella_vector, ruta_proyecto,
)

VERSION_SKLEARN = "1.9.1"


def leer_dataset(archivo, clases):
    vectores, etiquetas, grupos, origenes = [], [], [], []
    firmas = set()
    excluidas = Counter()
    contenido = archivo.read_bytes()
    with io.StringIO(contenido.decode("utf-8-sig"), newline="") as entrada:
        lector = csv.DictReader(entrada)
        if lector.fieldnames != list(METADATOS + CARACTERISTICAS):
            raise ValueError("El CSV no tiene el esquema del preparador RF.")
        for fila in lector:
            try:
                if None in fila or any(valor is None for valor in fila.values()):
                    raise ValueError
                clase = etiqueta_letra(fila["etiqueta"])
                if clase not in clases:
                    excluidas[clase] += 1
                    continue
                grupo = grupo_participante(fila["participante"])
                vector = [float(fila[campo]) for campo in CARACTERISTICAS]
                origen = fila["origen"]
                if origen not in {"historico", "captura"} or not np.isfinite(vector).all():
                    raise ValueError
                if origen == "historico" and (grupo or fila["sesion"]):
                    raise ValueError
                if origen == "captura" and (not grupo or grupo in {"anonimo", "anónimo"} or not fila["sesion"]):
                    raise ValueError
            except (ValueError, TypeError) as error:
                raise ValueError(f"Fila inválida del CSV en la línea {lector.line_num}.") from error
            firma = huella_vector(vector)
            if firma in firmas:
                raise ValueError(f"Vector repetido en la línea {lector.line_num}. Vuelve a preparar el CSV.")
            firmas.add(firma)
            vectores.append(vector)
            etiquetas.append(clase)
            grupos.append(grupo)
            origenes.append(origen)
    return (np.asarray(vectores), np.asarray(etiquetas), np.asarray(grupos), np.asarray(origenes),
            dict(excluidas), hashlib.sha256(contenido).hexdigest())


def separar(etiquetas, grupos, clases, fraccion, semilla):
    por_clase = {clase: len(set(grupos[etiquetas == clase])) for clase in clases}
    insuficientes = {clase: n for clase, n in por_clase.items() if n < 2}
    if insuficientes:
        raise ValueError(f"Se requieren al menos dos participantes distintos por clase: {insuficientes}")
    deseadas = set(clases)
    cortes = GroupShuffleSplit(n_splits=256, test_size=fraccion, random_state=semilla)
    candidatos = (
        (abs(len(prueba) / len(etiquetas) - fraccion), entrenamiento, prueba)
        for entrenamiento, prueba in cortes.split(etiquetas, groups=grupos)
        if set(etiquetas[entrenamiento]) == set(etiquetas[prueba]) == deseadas
    )
    mejor = min(candidatos, key=lambda candidato: candidato[0], default=None)
    if mejor is None:
        raise ValueError("No se encontró una división por participante con todas las clases en ambos conjuntos. "
                         "Revisa la cobertura por participante o ajusta --fraccion-prueba.")
    _, entrenamiento, prueba = mejor
    return entrenamiento, prueba, por_clase


def medir(reales, predicciones, clases):
    detalle = classification_report(reales, predicciones, labels=list(clases),
                                   output_dict=True, zero_division=0)
    orden = list(clases) + sorted(set(predicciones) - set(clases))
    matriz = confusion_matrix(reales, predicciones, labels=orden)
    return (
        {"accuracy": accuracy_score(reales, predicciones),
         "precision_macro": detalle["macro avg"]["precision"],
         "recall_macro": detalle["macro avg"]["recall"],
         "f1_macro": detalle["macro avg"]["f1-score"],
         "por_clase": {clase: detalle[clase] for clase in clases}},
        {"orden_clases": orden, "filas_reales_columnas_predichas": matriz.tolist()},
    )


def entrenar(dataset, clases, salida, *, arboles=100, profundidad=None, min_hoja=1,
             balancear=False, semilla=42, fraccion_prueba=0.25, hilos=1, historico_solo_entrenamiento=False,
             comparar_activo=False):
    clases = clases_autorizadas(clases)
    if len(clases) < 2:
        raise ValueError("El entrenamiento requiere al menos dos clases autorizadas.")
    if sklearn.__version__ != VERSION_SKLEARN:
        raise ValueError(f"El candidato requiere scikit-learn {VERSION_SKLEARN} para el servicio híbrido.")
    if not 0 < fraccion_prueba < 1:
        raise ValueError("--fraccion-prueba debe estar entre 0 y 1, sin incluir los extremos.")
    fuente = ruta_proyecto(dataset)
    destino = destino_nuevo(salida)
    x, y, grupos, origenes, excluidas, huella_dataset = leer_dataset(fuente, clases)
    nuevas = np.flatnonzero(origenes == "captura")
    historicas = np.flatnonzero(origenes == "historico")
    indices_entrenamiento, indices_prueba, por_grupo = separar(
        y[nuevas], grupos[nuevas], clases, fraccion_prueba, semilla,
    )
    entrenamiento, prueba = nuevas[indices_entrenamiento], nuevas[indices_prueba]
    if historico_solo_entrenamiento:
        entrenamiento = np.concatenate((entrenamiento, historicas))
    bosque = RandomForestClassifier(
        n_estimators=arboles, max_depth=profundidad, min_samples_leaf=min_hoja,
        class_weight="balanced" if balancear else None, random_state=semilla, n_jobs=hilos,
    )
    bosque.fit(x[entrenamiento], y[entrenamiento])
    serializado = pickle.dumps(bosque, protocol=pickle.HIGHEST_PROTOCOL)
    # Se comprueban los mismos bytes que se escribirán. El evaluador activo
    # verifica otra huella y conserva su ruta fija.
    candidato = pickle.loads(serializado)
    predicciones = candidato.predict(x[prueba])
    if candidato.n_features_in_ != len(CARACTERISTICAS) or set(candidato.classes_) != set(clases):
        raise ValueError("El candidato no tiene las clases o las 63 entradas esperadas.")
    metricas, confusion = medir(y[prueba], predicciones, clases)
    totales = Counter(y)
    por_entrenamiento = Counter(y[entrenamiento])
    por_prueba = Counter(y[prueba])
    informe = {
        "dataset": fuente.relative_to(RAIZ).as_posix(),
        "sha256_dataset": huella_dataset,
        "sha256_modelo": hashlib.sha256(serializado).hexdigest(),
        "scikit_learn": sklearn.__version__,
        "parametros": candidato.get_params(),
        "clases_modelo": candidato.classes_.tolist(),
        "caracteristicas": list(CARACTERISTICAS),
        "clases_excluidas": excluidas,
        "division": {
            "estrategia": "GroupShuffleSplit, hasta 256 cortes con todas las clases en ambos lados",
            "semilla": semilla, "fraccion_prueba_solicitada": fraccion_prueba,
            "fraccion_prueba_obtenida": len(prueba) / len(nuevas),
            "participantes_entrenamiento": sorted(set(grupos[entrenamiento]) - {""}),
            "participantes_prueba": sorted(set(grupos[prueba])),
        },
        "muestras_por_clase": {
            clase: {"total": totales[clase], "entrenamiento": por_entrenamiento[clase],
                    "prueba": por_prueba[clase], "participantes": por_grupo[clase]}
            for clase in clases
        },
        "historico": {
            "disponibles_por_clase": dict(Counter(y[historicas])),
            "usadas_para_entrenar": len(historicas) if historico_solo_entrenamiento else 0,
            "identidad_desconocida": True,
            "independencia_historico_declarada_por_operador": historico_solo_entrenamiento,
        },
        "clases_con_menos_de_20_muestras_nuevas_de_entrenamiento": {
            clase: n for clase in clases
            if (n := int(np.sum(y[nuevas[indices_entrenamiento]] == clase))) < 20
        },
        "metricas_prueba": metricas,
        "confusion": confusion,
    }
    if comparar_activo:
        activo = ReconocedorLegado().bosque
        referencia, matriz_activa = medir(y[prueba], activo.predict(x[prueba]), clases)
        informe["comparacion_activo"] = {
            "sha256": SHA256_MODELO,
            "criterio": "Mismo conjunto reservado, etiqueta de mayor probabilidad, sin filtro del traductor",
            "clases_sin_cobertura": sorted(set(clases) - set(activo.classes_)),
            "metricas_prueba": referencia,
            "confusion": matriz_activa,
        }
    destino.mkdir(parents=True, exist_ok=False)
    (destino / "modelo_senas.pkl").write_bytes(serializado)
    escribir_json(destino / "informe_entrenamiento.json", informe)
    with (destino / "matriz_confusion.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(("real/predicha", *clases))
        escritor.writerows((clase, *fila) for clase, fila in zip(clases, confusion["filas_reales_columnas_predichas"]))
    return informe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--clases", nargs="+", required=True)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--arboles", type=int, default=100)
    parser.add_argument("--profundidad", type=int)
    parser.add_argument("--min-hoja", type=int, default=1)
    parser.add_argument("--balancear", action="store_true")
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--fraccion-prueba", type=float, default=0.25)
    parser.add_argument("--hilos", type=int, default=1)
    parser.add_argument("--historico-solo-entrenamiento", action="store_true",
                        help="Declara que los participantes nuevos reservados nunca integraron el CSV antiguo.")
    parser.add_argument("--comparar-activo", action="store_true", help="Evalúa el RF activo en la misma prueba.")
    try:
        informe = entrenar(**vars(parser.parse_args()))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Error: {error}\n")
    print("Muestras por clase:", informe["muestras_por_clase"])
    print("Métricas de prueba:", informe["metricas_prueba"])


if __name__ == "__main__":
    main()
