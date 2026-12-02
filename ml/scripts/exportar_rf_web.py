"""Exporta los bosques de TRADCODE para inferencia estática en el navegador."""
import hashlib
import json
import pickle
from pathlib import Path

from ml.legado_rf.evaluar import ReconocedorLegado


def exportar(modelo):
    arboles = []
    for estimador in modelo.estimators_:
        a = estimador.tree_
        nodos = []
        for i, rasgo in enumerate(a.feature):
            if rasgo >= 0:
                nodos.append([int(rasgo), float(a.threshold[i]), int(a.children_left[i]), int(a.children_right[i])])
            else:
                nodos.append([round(float(p), 9) for p in a.value[i][0]])
        arboles.append(nodos)
    return {"clases": list(modelo.classes_), "arboles": arboles}


def main():
    raiz = Path(__file__).resolve().parents[2]
    candidato = raiz / "ml" / "candidatas" / "rf_8011_v2"
    informe = json.loads((candidato / "informe_entrenamiento.json").read_text(encoding="utf-8"))
    pesos = (candidato / "modelo_senas.pkl").read_bytes()
    huella = hashlib.sha256(pesos).hexdigest()
    if huella != informe["sha256_modelo"]:
        raise ValueError("El RF no coincide con su informe.")
    ampliado = pickle.loads(pesos)
    salida = raiz / "web" / "public" / "model" / "rf_8011.json"
    datos = {"version": 1, "sha256_modelo": huella,
             "legado": exportar(ReconocedorLegado().bosque), "ampliado": exportar(ampliado)}
    salida.write_text(json.dumps(datos, separators=(",", ":")), encoding="utf-8")
    print(salida, salida.stat().st_size)


if __name__ == "__main__":
    main()
