"""Enruta las letras locales y conserva el bosque original para las demás."""
import hashlib
import json
import pickle
from pathlib import Path

import sklearn
from sklearn.ensemble import RandomForestClassifier

from ml.legado_rf.evaluar import ReconocedorLegado, UMBRAL_ANTIGUO, normalizar

LETRAS_AMPLIADAS = frozenset("MNOPQR")
GESTOS_RF = frozenset({"BIEN", "MAL"})


class Bosque8011:
    def __init__(self, carpeta: Path | None = None):
        self.legado = ReconocedorLegado()
        self.ampliado = None
        self.version = "legado"
        if carpeta is None or not carpeta.exists():
            return

        informe = json.loads((carpeta / "informe_entrenamiento.json").read_text(encoding="utf-8"))
        pesos = (carpeta / "modelo_senas.pkl").read_bytes()
        if (informe["scikit_learn"] != sklearn.__version__
                or hashlib.sha256(pesos).hexdigest() != informe["sha256_modelo"]):
            raise ValueError("El Random Forest local no coincide con su informe.")
        modelo = pickle.loads(pesos)
        requeridas = {str(e) for e in self.legado.bosque.classes_} | LETRAS_AMPLIADAS
        if (not isinstance(modelo, RandomForestClassifier) or modelo.n_features_in_ != 63
                or list(modelo.classes_) != informe["clases_modelo"] or not requeridas.issubset(modelo.classes_)):
            raise ValueError("Faltan clases o características del Random Forest local.")
        self.ampliado = modelo
        self.version = carpeta.name

    @property
    def letras(self):
        clases = {str(e) for e in self.legado.bosque.classes_ if len(e) == 1}
        return sorted(clases | LETRAS_AMPLIADAS if self.ampliado is not None else clases)

    def puntuaciones(self, coordenadas, mano):
        if self.ampliado is not None:
            probabilidades = self.ampliado.predict_proba([normalizar(coordenadas, mano)])[0]
            indice = probabilidades.argmax()
            if self.ampliado.classes_[indice] in (LETRAS_AMPLIADAS | GESTOS_RF) and probabilidades[indice] >= UMBRAL_ANTIGUO:
                return [{"etiqueta": str(e), "p": float(p)} for e, p in zip(self.ampliado.classes_, probabilidades)
                        if e in self.letras or e in GESTOS_RF]
        return self.legado.puntuaciones(coordenadas, mano)
