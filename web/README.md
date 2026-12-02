# Interfaz de TRADCODE

React y TypeScript implementan el traductor y las lecciones. Vite compila las seis páginas HTML. MediaPipe Tasks detecta manos y postura. ONNX Runtime Web ejecuta en el navegador la GRU que sirve el backend.

Desde esta carpeta, con Node.js 24:

```powershell
npm.cmd ci
npm.cmd test
npm.cmd run build:hibrido
```

La entrega híbrida queda en `dist-hibrido/`. FastAPI sirve la aplicación en [el puerto 8011](http://127.0.0.1:8011/) y entrega el modelo de 52 clases por las rutas `/model/`. `npm.cmd run build` genera la variante de referencia de 8010 en `dist/`. Durante el desarrollo, `npm.cmd run dev` reenvía las rutas `/api` a 8010. Consulta el [README](../README.md) para iniciar la versión de entrega.

## Compilación para GitHub Pages

`npm.cmd run build:pages` genera `dist-pages/` con el modelo ONNX validado de 52 clases. La cámara, el reconocimiento con GRU, el deletreo, la voz, el modo recocha y las lecciones se ejecutan en el navegador. Se puede descargar el JSON de una captura. Para usar el Random Forest complementario y guardar capturas en el servidor, ejecuta la edición híbrida de FastAPI.

### Videos de saludos y despedidas

Las cinco lecciones se abren desde `saludos.html`. Se marcan como completadas cuando la GRU confirma el objetivo de práctica. La clave local `progresoTRADCODE:saludos-reconocidos` es independiente de las respuestas del cuestionario anterior y del progreso del abecedario.

La cámara reutiliza el visor del abecedario. MediaPipe muestra los puntos de manos y cuerpo y los puntos faciales básicos del detector de pose. El reconocimiento usa las etiquetas del modelo instalado. Para las expresiones de dos partes, la práctica confirma las etiquetas consecutivas de la GRU cuando no hay una clase para la expresión completa. Eso comprueba las detecciones de la aplicación y por sí solo no valida la ejecución de una seña LSC. ADIÓS requiere una GRU que incluya `ADIOS`, como la de 52 clases.

El catálogo `public/videos/saludos/catalogo.json` registra cinco clips locales del conjunto académico [LSC50, de Florez y colaboradores](https://doi.org/10.6084/m9.figshare.27383016.v1), con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se recodificaron para la web y se extrajo un fotograma de referencia de cada clip. La reproducción se realiza dentro de TRADCODE.

Para agregar una demostración, guarda un MP4 o WebM con permiso de uso en `public/videos/saludos/` y vincúlalo en el catálogo con el identificador de la lección y el crédito del recurso. Usa los identificadores `hola`, `buenos-dias`, `buenas-tardes`, `buenas-noches` y `adios`. Por ejemplo, para un clip de HOLA ya verificado:

```json
{
  "hola": { "archivo": "hola.mp4", "credito": "Nombre de la fuente y licencia del clip" }
}
```

Incluye el recurso y el catálogo al volver a compilar. Cada lección habilita la reproducción y la repetición cuando encuentra su entrada. Comprueba la variante y el movimiento completo con una fuente competente en LSC antes de incorporarlo.
