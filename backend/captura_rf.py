"""Pantalla local para recoger nuevas muestras de letras por participante y sesión."""

import re
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, HTTPException, Path as CampoRuta, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.capturas import Capturas, guardar_capturas
from ml.scripts.preparar_dataset_rf import LETRAS, etiqueta_letra, seleccionar_cuadro

RAIZ = Path(__file__).resolve().parents[1]
DIST = RAIZ / "web" / "dist-captura-rf"
CAPTURAS_RF = RAIZ / "ml" / "datos" / "capturas_rf"
HOST = "127.0.0.1"
PUERTO = 8012
ORIGEN = f"http://{HOST}:{PUERTO}"

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/")
def pantalla():
    return FileResponse(DIST / "captura-rf.html")


@app.post("/api/capturas/{sesion}")
def guardar(documento: Capturas, sesion: Annotated[str, CampoRuta(pattern=r"^P[0-9]{3,6}-S[0-9]{2,4}$")],
            peticion: Request):
    if peticion.headers.get("origin") not in (None, ORIGEN):
        raise HTTPException(403, "Abre el módulo desde su dirección local.")
    if not re.fullmatch(r"P[0-9]{3,6}-S[0-9]{2,4}", sesion):
        raise HTTPException(422, "Usa un código de sesión como P001-S01.")
    participante = sesion.split("-")[0]
    for indice, muestra in enumerate(documento.muestras, start=1):
        letra = etiqueta_letra(muestra.etiqueta)
        if muestra.persona.upper() != participante or letra not in LETRAS:
            raise HTTPException(422, f"La muestra {indice} tiene una letra o un participante inválido.")
        try:
            seleccionar_cuadro(muestra)
        except ValueError as error:
            raise HTTPException(422, f"Muestra {indice} ({letra}): {error}.") from error
        muestra.persona = participante
        muestra.etiqueta = letra
    raiz = CAPTURAS_RF.resolve()
    destino = (CAPTURAS_RF / sesion).resolve()
    if not raiz.is_relative_to(RAIZ) or destino != raiz / sesion:
        raise HTTPException(409, "La carpeta de sesión está fuera del destino autorizado.")
    return guardar_capturas(documento, destino, sesiones=raiz)


app.mount("/", StaticFiles(directory=DIST, check_dir=False), name="captura")


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PUERTO)
