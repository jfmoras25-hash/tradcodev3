"""Pruebas sintéticas. No usan capturas ni modelos de producción."""

import copy
import csv
import json
import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ml.legado_rf.evaluar import normalizar
from ml.scripts.entrenar_rf import entrenar, separar
from ml.scripts.preparar_dataset_rf import (
    CARACTERISTICAS, COLUMNAS_HISTORICAS, SALIDAS, clases_autorizadas, preparar,
)


def mano_sintetica(flexion, variante):
    return [[i / 50, flexion * (i % 4) / 20, (i % 3) * variante / 20] for i in range(21)]


def muestra(etiqueta, participante, mano, *, lado="derecha"):
    ranuras = [mano, None] if lado == "derecha" else [None, mano]
    return {
        "etiqueta": etiqueta, "persona": participante, "aspect": 1.5,
        "fecha": "2026-11-01T12:00:00Z",
        "cuadros": [{"manos": copy.deepcopy(ranuras), "pose": None} for _ in range(6)],
    }


class FlujoRF(unittest.TestCase):
    def setUp(self):
        SALIDAS.mkdir(exist_ok=True)
        temporal = TemporaryDirectory(prefix="prueba-rf-", dir=SALIDAS)
        self.addCleanup(temporal.cleanup)
        self.raiz = Path(temporal.name)

    def guardar(self, nombre, datos):
        ruta = self.raiz / nombre
        ruta.write_text(json.dumps({
            "formato": "lsc-capturas", "version": 1, "seq_len": 6,
            "version_caracteristicas": 1, "muestras": datos,
        }, ensure_ascii=False), encoding="utf-8")
        return ruta

    def test_preparacion_y_descartes(self):
        puntos = mano_sintetica(1, 0.3)
        original = muestra(" N\u0303 ", "Persona 01", puntos, lado="izquierda")
        original["cuadros"][3]["manos"] = [None, None]
        repetida = copy.deepcopy(original)
        repetida["etiqueta"] = "nn"
        repetida["fecha"] = "2026-11-02T12:00:00Z"
        invalida = muestra("A", "Persona 02", puntos[:20])
        insuficiente = muestra("A", "Persona 02", mano_sintetica(1, 0.4))
        for cuadro in insuficiente["cuadros"][2:]:
            cuadro["manos"] = [None, None]
        conflicto = mano_sintetica(2, 0.7)
        uno = self.guardar("a.json", [original, invalida, insuficiente,
                                     muestra("A", "Persona 02", conflicto)])
        dos = self.guardar("b.json", [repetida, muestra("A_", "Persona 03", puntos),
                                     muestra("Ñ", "Persona 03", conflicto),
                                     muestra("A", "anonimo", puntos)])
        salida = self.raiz / "preparado"
        informe = preparar([("sesion-2", dos), ("sesion-1", uno)], ["A", "Ñ"], salida)
        self.assertEqual(informe["muestras_por_clase"], {"A": 0, "NN": 1})
        self.assertEqual(informe["motivos_descarte"], {
            "muestra_invalida": 1, "mano_insuficiente": 1, "etiqueta_no_autorizada": 1,
            "participante_anonimo": 1, "duplicado_exacto": 1, "duplicado_etiqueta_en_conflicto": 2,
        })
        with (salida / "dataset.csv").open(encoding="utf-8", newline="") as archivo:
            fila, = csv.DictReader(archivo)
        self.assertEqual((fila["etiqueta"], fila["participante"], fila["sesion"], fila["cuadro"], fila["mano"]),
                         ("NN", "Persona 01", "sesion-1", "3", "izquierda"))
        self.assertTrue(fila["archivo"].endswith("/a.json"))
        self.assertEqual(len(CARACTERISTICAS), 63)
        np.testing.assert_array_equal([float(fila[c]) for c in CARACTERISTICAS],
                                      normalizar(np.ravel(puntos), "izquierda"))
        with self.assertRaisesRegex(ValueError, "ya existe"):
            preparar([("sesion-1", uno)], ["NN"], salida)
        for clases in (["Ñ", "NN"], ["A_"], ["BIEN"]):
            with self.assertRaises(ValueError):
                clases_autorizadas(clases)

    def test_entrenamiento_y_prediccion_del_pickle(self):
        muestras = [muestra(letra, f"P{persona}" if intento == 0 else f" p{persona} ",
                            mano_sintetica(1 + clase * 3, 0.1 * persona + 0.01 * intento))
                    for persona in range(1, 5)
                    for clase, letra in enumerate(("A", "Ñ"))
                    for intento in range(2)]
        archivo = self.guardar("sinteticas.json", muestras)
        datos = self.raiz / "sintetico"
        preparar([("sesion-sintetica", archivo)], ["A", "NN"], datos)
        destino = self.raiz / "candidato"
        informe = entrenar(datos / "dataset.csv", ["A", "Ñ"], destino, arboles=8)
        division = informe["division"]
        self.assertFalse(set(division["participantes_entrenamiento"]) & set(division["participantes_prueba"]))
        self.assertEqual(len(division["participantes_prueba"]), 1)
        self.assertEqual(informe["muestras_por_clase"]["NN"], {
            "total": 8, "entrenamiento": 6, "prueba": 2, "participantes": 4,
        })
        self.assertEqual(informe["confusion"]["orden_clases"], ["A", "NN"])
        self.assertEqual(np.sum(informe["confusion"]["filas_reales_columnas_predichas"]), 4)
        self.assertTrue((destino / "matriz_confusion.csv").is_file())
        self.assertTrue((destino / "informe_entrenamiento.json").is_file())
        bosque = pickle.loads((destino / "modelo_senas.pkl").read_bytes())
        self.assertEqual(bosque.n_features_in_, 63)
        salida = bosque.predict_proba([normalizar(np.ravel(mano_sintetica(1, 0.23)))])
        self.assertEqual(salida.shape, (1, 2))
        np.testing.assert_allclose(salida.sum(axis=1), [1])
        with self.assertRaisesRegex(ValueError, "ya existe"):
            entrenar(datos / "dataset.csv", ["A", "NN"], destino, arboles=8)

    def test_division_rechaza_clase_sin_participantes_independientes(self):
        with self.assertRaisesRegex(ValueError, "dos participantes"):
            separar(np.array(["A", "A", "NN", "NN"]), np.array(["p1", "p2", "p1", "p1"]),
                    ["A", "NN"], 0.5, 42)

    def test_historico_y_nuevas_sesiones(self):
        archivo = self.guardar("letras.json", [
            muestra(letra, f"P{persona:03}", mano_sintetica(clase + 1, persona / 10))
            for persona in range(1, 5) for clase, letra in enumerate(("A", "Ñ"))
        ])
        sesiones = self.raiz / "sesiones"
        subcarpeta = sesiones / "tanda"
        subcarpeta.mkdir(parents=True)
        archivo.rename(subcarpeta / archivo.name)
        historico = self.raiz / "historico.csv"
        with historico.open("w", encoding="utf-8", newline="") as salida:
            escritor = csv.writer(salida)
            escritor.writerow(["letra", *COLUMNAS_HISTORICAS])
            escritor.writerow(["A", *np.ravel(mano_sintetica(1, 0.1))])
            escritor.writerow(["A", *np.ravel(mano_sintetica(1, 0.5))])
            escritor.writerow(["BIEN", *np.ravel(mano_sintetica(1, 0.6))])
            escritor.writerow(["Ñ", "NaN"])
        datos = self.raiz / "mixto"
        informe = preparar([], ["A", "Ñ"], datos, sesiones=sesiones, historico=historico)
        self.assertEqual(informe["motivos_descarte"], {
            "etiqueta_no_autorizada": 1, "fila_historica_invalida": 1, "duplicado_entre_fuentes": 2,
        })
        self.assertEqual(informe["muestras_por_origen"], {"captura": 7, "historico": 1})
        with (datos / "dataset.csv").open(encoding="utf-8", newline="") as entrada:
            filas = list(csv.DictReader(entrada))
        historica, = [fila for fila in filas if fila["origen"] == "historico"]
        self.assertEqual((historica["participante"], historica["sesion"]), ("", ""))
        self.assertTrue(all(fila["sesion"] == "tanda" for fila in filas if fila["origen"] == "captura"))
        csv_rf = datos / "dataset.csv"
        base = entrenar(csv_rf, ["A", "Ñ"], self.raiz / "base", arboles=4)
        self.assertEqual(base["historico"]["usadas_para_entrenar"], 0)
        with patch("ml.scripts.entrenar_rf.ReconocedorLegado") as activo:
            bosque = activo.return_value.bosque
            bosque.classes_ = ["A", "MAL"]
            bosque.predict.side_effect = lambda filas: np.repeat("MAL", len(filas))
            mixto = entrenar(csv_rf, ["A", "Ñ"], self.raiz / "candidato", arboles=4,
                             historico_solo_entrenamiento=True, comparar_activo=True)
        self.assertEqual(mixto["historico"]["usadas_para_entrenar"], 1)
        self.assertEqual(base["division"], mixto["division"])
        self.assertEqual(mixto["comparacion_activo"]["clases_sin_cobertura"], ["NN"])
        self.assertIn("MAL", mixto["comparacion_activo"]["confusion"]["orden_clases"])

    def test_api_valida_y_guarda_sesiones_sin_repetir(self):
        from fastapi import HTTPException, Request
        from backend import captura_rf
        from backend.capturas import Capturas

        archivo = self.guardar("letra.json", [muestra("Ñ", "P001", mano_sintetica(1, 0.3))])
        doc = Capturas.model_validate_json(archivo.read_text(encoding="utf-8"))
        local = Request({"type": "http", "headers": [(b"origin", captura_rf.ORIGEN.encode())]})
        externo = Request({"type": "http", "headers": [(b"origin", b"https://example.invalid")]})
        destino = self.raiz / "capturas"
        with patch.object(captura_rf, "CAPTURAS_RF", destino):
            with self.assertRaises(HTTPException) as error:
                captura_rf.guardar(doc, "P001-S01", externo)
            self.assertEqual(error.exception.status_code, 403)
            with self.assertRaises(HTTPException):
                captura_rf.guardar(doc, "P002-S01", local)
            self.assertEqual(captura_rf.guardar(doc, "P001-S01", local), {"guardadas": 1, "duplicadas": 0})
            self.assertEqual(captura_rf.guardar(doc, "P001-S02", local), {"guardadas": 0, "duplicadas": 1})
        guardada, = destino.glob("*/*.json")
        self.assertEqual(json.loads(guardada.read_text(encoding="utf-8"))["muestras"][0]["etiqueta"], "NN")


if __name__ == "__main__":
    unittest.main()
