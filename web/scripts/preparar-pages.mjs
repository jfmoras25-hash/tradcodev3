import { createHash } from 'node:crypto'
import { copyFile, readFile, writeFile } from 'node:fs/promises'

const origen = new URL('../../ml/candidatas/gru_52/', import.meta.url)
const salida = new URL('../dist-pages/', import.meta.url)
const manifiesto = JSON.parse(await readFile(new URL('exportacion.json', origen), 'utf8'))
const config = JSON.parse(await readFile(new URL('config.json', origen), 'utf8'))
const manifiestoRF = JSON.parse(await readFile(new URL('../../ml/candidatas/rf_8011_v2/informe_entrenamiento.json', import.meta.url), 'utf8'))
const bosque = JSON.parse(await readFile(new URL('model/rf_8011.json', salida), 'utf8'))
if (manifiesto.clases !== 52 || config.modelo !== 'GRU' || new Set(config.etiquetas).size !== 52) {
  throw new Error('GitHub Pages requiere la GRU validada de 52 categorías.')
}
const gestosRF = ['BIEN', 'MAL']
const etiquetas = [...new Set([...config.etiquetas, ...gestosRF])]
if (etiquetas.length !== 54 || bosque.sha256_modelo !== manifiestoRF.sha256_modelo ||
    !gestosRF.every((etiqueta) => bosque.ampliado.clases.includes(etiqueta))) {
  throw new Error('GitHub Pages requiere el sistema híbrido validado de 54 etiquetas.')
}

for (const nombre of ['config.json', 'modelo.onnx']) {
  const archivo = new URL(nombre, origen)
  const huella = createHash('sha256').update(await readFile(archivo)).digest('hex')
  if (huella !== manifiesto.exportacion_sha256[nombre]) throw new Error(`Huella inesperada de ${nombre}`)
  await copyFile(archivo, new URL(`model/${nombre}`, salida))
}
await writeFile(new URL('model/reconocimiento.json', salida), JSON.stringify({
  categorias: etiquetas.length,
  categorias_gru: config.etiquetas.length,
  etiquetas,
  gestos_rf: gestosRF,
}))
await writeFile(new URL('.nojekyll', salida), '')
