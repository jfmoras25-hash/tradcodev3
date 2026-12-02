# Captura de letras y entrenamiento de un Random Forest candidato

## 1. Graba tu primera tanda

Abre <http://127.0.0.1:8012/> en Edge. Si el módulo local está cerrado, abre PowerShell en la raíz de TRADCODE_LSC_BASE y ejecuta:

```powershell
.\ml\.venv\Scripts\python.exe -B -m backend.captura_rf
```

Si todavía no existe la compilación de captura, ejecuta primero desde esa raíz:

```powershell
Set-Location .\web
npm.cmd run build:captura-rf
Set-Location ..
```

1. Usa **P001** como código si eres la primera persona y **S01** para la primera sesión. Usa **P002** para otra persona. Al volver otro día conserva el mismo código de participante y cambia la sesión a **S02**.
2. Pulsa **Activar cámara** y permite el acceso. Deja visible solo la mano que hace la letra.
3. Escoge una letra en el menú. Para la Ñ, elige **Ñ**. El sistema la escribe como **NN** en el JSON.
4. Deja **10** en **Ejemplos seguidos** y pulsa **Grabar**. Mantén la letra durante cada toma y relaja la mano durante la pausa. Conviene variar la distancia y el ángulo entre tomas y hacer varias sesiones.
5. Pulsa **Guardar en TRADCODE** y verifica el mensaje de guardadas y repetidas. Para P001 y S01, el servidor crea un JSON por muestra en `ml/datos/capturas_rf/P001-S01/`. **Descargar JSON** crea una copia en Descargas. Colócala en la carpeta de la sesión correspondiente si necesitas importarla manualmente.
6. Después de guardar, puedes limpiar con **Borrar todo** para vaciar la lista de pantalla y cambiar de sesión. **Quitar último** y **Borrar todo** actúan sobre la lista de pantalla. Los JSON guardados permanecen en disco.

El módulo exige códigos de persona y sesión, lista cerrada de letras y seis cuadros. Para guardar se requieren al menos tres cuadros de la misma mano, sin una segunda mano visible en esos cuadros y con una escala válida. Rechaza reenvíos idénticos de la misma persona en distintas sesiones. El preparador revisa de nuevo la calidad y los duplicados incluso entre fuentes o personas. La posición correcta de la letra requiere revisión humana.

## 2. Prioridad de captura

| Prioridad | Letras | Motivo |
| --- | --- | --- |
| Completar letras ausentes del CSV con una configuración de mano distinguible en un cuadro | G, H, N, Ñ, P, Q, R, S, T, U, V, W, X, Y | Verifica primero la forma LSC y si la variante requiere movimiento. |
| Ampliar clases con poco histórico | M, O | Hay 26 y 27 muestras respectivamente. O no está en el bosque activo. |
| Evaluar y reforzar solo si el error se repite | F/D, E/C, L/D | Pares señalados en la auditoría previa. Una medición con personas nuevas debe confirmar el problema. |
| Modelar como secuencia | J, Z y cualquier variante de LSC cuyo movimiento sea definitorio | Un solo cuadro pierde trayectoria y orden. Déjalas en GRU cuando el modelo las cubra. |

El histórico ya tiene 100 muestras de A, B, C, D, E, F, I, K y L. Aprovecha esas tomas. Para evaluar una letra con ellas aún necesitas tomas nuevas de personas identificadas, incluyendo personas ajenas al conjunto histórico. Dos personas por clase es el mínimo técnico del entrenador. Reúne preferiblemente cuatro o más personas por letra y repite en varias sesiones. Mantén el mismo código para una misma persona.

## 3. Preparar el dataset conjunto

Se recuperó una copia idéntica de `Backend/dataset.csv` del proyecto anterior en `ml/datos/rf_historico/dataset.csv`. Su SHA-256 es `4ac0396cc9505f8ee5cf410fc5f91b3fcbb828469076cd2de03e42e6342056b2`. Las 1.153 filas tienen 63 coordenadas válidas y ninguna está repetida de forma exacta. Incluyen 100 de BIEN y 100 de MAL, que se excluyen del abecedario. El guardado antiguo reflejaba la izquierda antes de escribir. El conversor centra y escala con el mismo [normalizador del RF activo](evaluar.py) sin volver a reflejar. Se comparó la salida con el normalizador antiguo en cada fila.

Ejemplo desde la raíz en PowerShell. Edita `$clasesRf` para incluir solo letras que quieres preparar en esta versión. Usa un nombre de salida nuevo en cada ejecución.

```powershell
$clasesRf = 'A','B','C','D','E','F','I','K','L','M','O','G','H','NN'
.\ml\.venv\Scripts\python.exe -B -m ml.scripts.preparar_dataset_rf `
  --historico .\ml\datos\rf_historico\dataset.csv `
  --sesiones .\ml\datos\capturas_rf `
  --clases $clasesRf --salida .\ml\modelos_rf\dataset_v1
```

`--sesiones` descubre las subcarpetas con JSON. También puedes seleccionar una sesión explícita con `--entrada SESION RUTA`. El resultado incluye etiqueta, procedencia, participante, sesión, ruta relativa, muestra, fecha, cuadro, mano y 63 características numéricas. Para los JSON el orden de selección es 4, 3, 5, 2, 6, 1. El histórico conserva vacíos los campos que nunca registró. Si un vector idéntico aparece en el histórico y las capturas nuevas, entre participantes o con etiquetas en conflicto, se descartan todas las copias de ese vector. En otros duplicados se conserva una. Revisa `informe_preparacion.json` para ver cantidades y motivos. El histórico, las capturas y las salidas están excluidos de Git.

## 4. Entrenar y comparar cuando haya participantes suficientes

El entrenador usa scikit-learn 1.9.1 y requiere al menos dos letras y dos participantes nuevos por letra. Selecciona un corte reproducible por persona con todas las letras en ambos conjuntos. Si no encuentra el corte, ajusta la cobertura de los datos o `--fraccion-prueba`. El conjunto de prueba siempre proviene de las nuevas capturas. Para incluir el CSV en el entrenamiento usa `--historico-solo-entrenamiento` únicamente si puedes confirmar que las nuevas personas no participaron en el histórico. Ante la duda, omite esa opción y el entrenador usará solo las capturas identificadas.

```powershell
.\ml\.venv\Scripts\python.exe -B -m ml.scripts.entrenar_rf `
  --dataset .\ml\modelos_rf\dataset_v1\dataset.csv --clases $clasesRf `
  --arboles 100 --semilla 42 --fraccion-prueba 0.25 --comparar-activo `
  --salida .\ml\modelos_rf\candidato_v1
```

Si se conoce la independencia del histórico, añade `--historico-solo-entrenamiento` al comando. También puedes configurar `--profundidad`, `--min-hoja`, `--balancear` y `--hilos`. La salida incluye `modelo_senas.pkl`, `matriz_confusion.csv` e `informe_entrenamiento.json` con acierto, precisión, recall, F1 macro, resultados por letra, cantidades y aviso de clases con menos de 20 tomas nuevas de entrenamiento. La comparación calcula la primera etiqueta del RF candidato y del activo en las mismas tomas reservadas. Advierte qué letras no cubre el activo. El umbral y la combinación con GRU se evalúan por separado antes de publicar.

## 5. Negativos y publicación posterior

Para una etapa de rechazo, reúne tomas separadas de poses de reposo, transiciones y movimientos cotidianos con la misma organización de personas y sesiones. Las escenas sin manos sirven para comprobar el rechazo por MediaPipe. Un RF de una mano requiere 21 puntos, así que una escena sin mano queda fuera de su entrenamiento. Evalúa falsos positivos y falsos rechazos en personas reservadas antes de elegir entre un umbral y una clase negativa. La captura de letras de esta etapa no ofrece NADA.

La activación dependerá de la evaluación y la aprobación del candidato. Después se revisarán las letras habilitadas, versión y huella del modelo, rechazo por confianza y comportamiento híbrido con la GRU. Las pruebas de esta etapa usan geometría sintética para comprobar el flujo de software.

```powershell
.\ml\.venv\Scripts\python.exe -B -m unittest -v ml.tests.test_flujo_rf
```
