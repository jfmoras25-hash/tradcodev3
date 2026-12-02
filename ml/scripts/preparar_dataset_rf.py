"""Convierte capturas autorizadas en un CSV de una mano por toma para RF."""

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from backend.capturas import Capturas
from ml.legado_rf.evaluar import mano_de_cuadro, normalizar

RAIZ = Path(__file__).resolve().parents[2]
SALIDAS = RAIZ / "ml" / "modelos_rf"
LETRAS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | {"NN"}
CARACTERISTICAS = tuple(f"{eje}{punto}" for punto in range(21) for eje in "xyz")
METADATOS = ("etiqueta", "participante", "sesion", "archivo", "muestra", "fecha", "cuadro", "mano", "origen")
COLUMNAS_HISTORICAS = tuple(f"{eje}{punto}" for punto in range(1, 22) for eje in "xyz")
# Cuadros numerados desde 1. Ante un empate de distancia se elige el anterior.
ORDEN_CUADROS = (4, 3, 5, 2, 6, 1)
MIN_CUADROS = 3


def etiqueta_letra(texto):
    etiqueta = unicodedata.normalize("NFC", texto.strip()).upper()
    return "NN" if etiqueta == "Ñ" else etiqueta


def clases_autorizadas(nombres, *, incluir_gestos=False):
    clases = tuple(etiqueta_letra(nombre) for nombre in nombres)
    permitidas = LETRAS | {"BIEN", "MAL"} if incluir_gestos else LETRAS
    if not clases or set(clases) - permitidas or len(set(clases)) != len(clases):
        raise ValueError("Indica etiquetas autorizadas y únicas. Usa Ñ o NN una sola vez.")
    return clases


def grupo_participante(nombre):
    return " ".join(unicodedata.normalize("NFKC", nombre).casefold().split())


def ruta_proyecto(ruta):
    ruta = Path(ruta).resolve()
    if not ruta.is_relative_to(RAIZ):
        raise ValueError(f"La ruta debe estar dentro de TRADCODE_LSC_BASE: {ruta}")
    return ruta


def destino_nuevo(ruta):
    ruta = ruta_proyecto(ruta)
    if ruta == SALIDAS or not ruta.is_relative_to(SALIDAS):
        raise ValueError("La salida debe ser una carpeta nueva dentro de ml/modelos_rf.")
    if ruta.exists():
        raise ValueError(f"La salida ya existe: {ruta}")
    return ruta


def escribir_json(ruta, datos):
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def huella_vector(valores):
    # Canoniza el cero con signo y fija el orden de bytes para reproducibilidad.
    vector = np.asarray(valores, dtype="<f8")
    return hashlib.sha256(np.where(vector == 0, 0.0, vector).astype("<f8").tobytes()).hexdigest()


def archivos_de_captura(entradas):
    archivos = {}
    for sesion, origen in entradas:
        sesion = sesion.strip()
        if not sesion:
            raise ValueError("Cada entrada debe indicar un identificador de sesión.")
        ruta = ruta_proyecto(origen)
        encontrados = sorted(ruta.glob("*.json")) if ruta.is_dir() else [ruta]
        if not encontrados:
            raise ValueError(f"No hay archivos JSON en {ruta}")
        for archivo in encontrados:
            archivo = ruta_proyecto(archivo)
            if not archivo.is_file() or archivo.suffix.lower() != ".json":
                raise ValueError(f"Captura JSON no encontrada: {archivo}")
            if archivo in archivos and archivos[archivo] != sesion:
                raise ValueError(f"El mismo archivo tiene dos sesiones asignadas: {archivo}")
            archivos[archivo] = sesion
    return sorted(archivos.items())


def seleccionar_cuadro(muestra):
    cuadros_validos = []
    for numero in ORDEN_CUADROS:
        cuadro = muestra.cuadros[numero - 1]
        if sum(mano is not None for mano in cuadro.manos) != 1:
            continue
        coordenadas, mano = mano_de_cuadro(cuadro.manos)
        valores = vector_valido(coordenadas, mano)
        if valores is not None:
            cuadros_validos.append((numero, mano, valores))
    conteos = Counter(mano for _, mano, _ in cuadros_validos)
    for cuadro in cuadros_validos:
        if conteos[cuadro[1]] >= MIN_CUADROS:
            return cuadro
    raise ValueError("menos de tres cuadros válidos con la misma mano y sin una segunda mano visible")


def vector_valido(coordenadas, mano):
    puntos = coordenadas.reshape(21, 3)
    if not np.isfinite(puntos).all():
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        escala = np.linalg.norm(puntos[9] - puntos[0])
        if not np.isfinite(escala) or escala <= 0:
            return None
        valores = normalizar(coordenadas, mano)
    return valores if np.isfinite(valores).all() else None


def leer_historico(ruta, clases, descartes):
    ruta = ruta_proyecto(ruta)
    origen = {"archivo": ruta.relative_to(RAIZ).as_posix(), "origen": "historico"}
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        lector = csv.DictReader(archivo)
        if lector.fieldnames != ["letra", *COLUMNAS_HISTORICAS]:
            raise ValueError("El CSV histórico requiere letra y los 63 campos x1,y1,z1,…,x21,y21,z21.")
        for fila in lector:
            referencia = {**origen, "muestra": lector.line_num}
            etiqueta = etiqueta_letra(fila["letra"] or "")
            if etiqueta not in clases:
                descartes.append({**referencia, "etiqueta": etiqueta, "motivo": "etiqueta_no_autorizada"})
                continue
            try:
                if None in fila:
                    raise ValueError
                coordenadas = np.array([float(fila[clave]) for clave in COLUMNAS_HISTORICAS])
                # La aplicación histórica ya reflejaba la izquierda antes de
                # guardar. Aquí solo falta centrar y escalar, una sola vez.
                vector = vector_valido(coordenadas, "derecha")
                if vector is None:
                    raise ValueError
            except (ValueError, TypeError):
                descartes.append({**referencia, "motivo": "fila_historica_invalida"})
                continue
            yield ({
                **referencia, "etiqueta": etiqueta, "participante": "", "sesion": "",
                "cuadro": "", "fecha": "", "mano": "canonizada",
            }, vector)


def preparar(entradas, clases, salida, *, historico=None, sesiones=None, incluir_gestos=False):
    clases = clases_autorizadas(clases, incluir_gestos=incluir_gestos)
    destino = destino_nuevo(salida)
    por_vector = defaultdict(list)
    descartes = []
    entradas = list(entradas)
    if sesiones is not None:
        carpeta = ruta_proyecto(sesiones)
        entradas.extend((sesion.name, sesion) for sesion in sorted(carpeta.iterdir())
                        if sesion.is_dir() and any(sesion.glob("*.json")))
    if not entradas and historico is None:
        raise ValueError("Indica al menos una fuente con --entrada, --sesiones o --historico.")
    archivos = archivos_de_captura(entradas)
    leidas = 0
    for ruta, sesion in archivos:
        origen = {"archivo": ruta.relative_to(RAIZ).as_posix(), "sesion": sesion, "origen": "captura"}
        try:
            doc = json.loads(ruta.read_text(encoding="utf-8-sig"))
            if not isinstance(doc, dict) or not isinstance(doc.get("muestras"), list) or not doc["muestras"]:
                raise ValueError("se esperaba un documento con una lista no vacía de muestras")
        except (OSError, ValueError) as error:
            descartes.append({**origen, "motivo": "archivo_invalido", "detalle": str(error)})
            continue
        # Los JSON descargados pueden tener más de 50 muestras. El límite de
        # Capturas corresponde a lotes HTTP, así que se valida una por vez.
        for indice, datos in enumerate(doc["muestras"], start=1):
            leidas += 1
            procedencia = {**origen, "muestra": indice}
            try:
                muestra = Capturas.model_validate({**doc, "muestras": [datos]}).muestras[0]
            except ValidationError as error:
                descartes.append({
                    **procedencia, "motivo": "muestra_invalida",
                    "campos": [list(e["loc"]) for e in error.errors(include_input=False)],
                })
                continue
            etiqueta = etiqueta_letra(muestra.etiqueta)
            if etiqueta not in clases:
                descartes.append({**procedencia, "motivo": "etiqueta_no_autorizada", "etiqueta": etiqueta})
                continue
            if grupo_participante(muestra.persona) in {"anonimo", "anónimo"}:
                descartes.append({**procedencia, "motivo": "participante_anonimo"})
                continue
            try:
                cuadro, mano, vector = seleccionar_cuadro(muestra)
            except ValueError as error:
                descartes.append({**procedencia, "motivo": "mano_insuficiente", "detalle": str(error)})
                continue
            fila = {
                **procedencia, "etiqueta": etiqueta, "participante": muestra.persona,
                "fecha": muestra.fecha, "cuadro": cuadro, "mano": mano,
            }
            por_vector[huella_vector(vector)].append((fila, vector))
    if historico is not None:
        for fila, vector in leer_historico(historico, clases, descartes):
            por_vector[huella_vector(vector)].append((fila, vector))

    aceptadas = []
    for repetidas in por_vector.values():
        if len({fila["etiqueta"] for fila, _ in repetidas}) > 1:
            descartes.extend({**fila, "motivo": "duplicado_etiqueta_en_conflicto"} for fila, _ in repetidas)
            continue
        if len({fila["origen"] for fila, _ in repetidas}) > 1:
            # Una captura idéntica al histórico no puede medir al RF activo.
            descartes.extend({**fila, "motivo": "duplicado_entre_fuentes"} for fila, _ in repetidas)
            continue
        if len({grupo_participante(fila["participante"]) for fila, _ in repetidas}) > 1:
            descartes.extend({**fila, "motivo": "duplicado_entre_participantes"} for fila, _ in repetidas)
            continue
        primera, _ = repetidas[0]
        aceptadas.append(repetidas[0])
        referencia = {clave: primera[clave] for clave in ("archivo", "muestra")}
        descartes.extend({**fila, "motivo": "duplicado_exacto", "primera": referencia} for fila, _ in repetidas[1:])

    conteo = Counter(fila["etiqueta"] for fila, _ in aceptadas)
    informe = {
        "clases_autorizadas": list(clases), "caracteristicas": list(CARACTERISTICAS),
        "orden_cuadros": list(ORDEN_CUADROS), "min_cuadros_validos": MIN_CUADROS,
        "archivos_leidos": len(archivos), "muestras_leidas": leidas,
        "csv_historico": ruta_proyecto(historico).relative_to(RAIZ).as_posix() if historico else None,
        "muestras_por_origen": dict(Counter(fila["origen"] for fila, _ in aceptadas)),
        "muestras_por_clase": {letra: conteo[letra] for letra in clases},
        "muestras_por_clase_y_origen": {
            origen: dict(Counter(fila["etiqueta"] for fila, _ in aceptadas if fila["origen"] == origen))
            for origen in ("historico", "captura")
        },
        "participantes": len({grupo_participante(fila["participante"]) for fila, _ in aceptadas if fila["participante"]}),
        "motivos_descarte": dict(Counter(d["motivo"] for d in descartes)),
        "descartes": descartes,
    }
    destino.mkdir(parents=True, exist_ok=False)
    with (destino / "dataset.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=METADATOS + CARACTERISTICAS)
        escritor.writeheader()
        for fila, vector in aceptadas:
            escritor.writerow({**fila, **dict(zip(CARACTERISTICAS, vector.tolist()))})
    escribir_json(destino / "informe_preparacion.json", informe)
    return informe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrada", nargs=2, action="append", default=[], metavar=("SESION", "RUTA"),
                        help="Sesión y archivo o carpeta de JSON. Repetible.")
    parser.add_argument("--historico", type=Path, help="Copia del CSV histórico ya canonizado en lateralidad.")
    parser.add_argument("--sesiones", type=Path, help="Carpeta que contiene una subcarpeta por sesión.")
    parser.add_argument("--clases", nargs="+", required=True)
    parser.add_argument("--incluir-gestos", action="store_true", help="Autoriza también BIEN y MAL.")
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    try:
        informe = preparar(args.entrada, args.clases, args.salida, historico=args.historico, sesiones=args.sesiones,
                           incluir_gestos=args.incluir_gestos)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    print("Muestras por clase:", informe["muestras_por_clase"])
    print("Descarte:", informe["motivos_descarte"])
    print("Salida:", args.salida)


if __name__ == "__main__":
    main()
