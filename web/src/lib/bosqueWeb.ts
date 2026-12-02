import type { CuadroCrudo } from './features'
import type { Candidato } from './reconocimientoHibrido'
import { rutaPublica } from './rutas'

type Bosque = { clases: string[]; arboles: number[][][] }
type ModeloWeb = { version: number; legado: Bosque; ampliado: Bosque }
const AGREGADAS = new Set(['M', 'N', 'O', 'P', 'Q', 'R', 'BIEN', 'MAL'])
let carga: Promise<ModeloWeb> | undefined

export function normalizarManoRF(manos: CuadroCrudo['manos']): Float32Array | undefined {
  const mano = manos[0] ?? manos[1]
  if (!mano || mano.length !== 21) return
  const [x0, y0, z0] = mano[0]
  const izquierda = manos[0] === null
  const relativos = mano.map(([x, y, z]) => [(izquierda ? 2 * x0 - x : x) - x0, y - y0, z - z0])
  const escala = Math.hypot(...relativos[9]) || 1
  return Float32Array.from(relativos.flat().map((valor) => valor / escala))
}

function predecir(modelo: Bosque, rasgos: Float32Array): Candidato[] {
  const suma = new Float64Array(modelo.clases.length)
  for (const arbol of modelo.arboles) {
    let nodo = arbol[0]
    // Una rama tiene cuatro campos. Las hojas guardan una probabilidad por clase.
    while (nodo.length === 4) {
      const [campo, umbral, izq, der] = nodo
      nodo = arbol[rasgos[campo] <= umbral ? izq : der]
    }
    for (let i = 0; i < suma.length; i++) suma[i] += nodo[i]
  }
  return modelo.clases.map((etiqueta, i): Candidato => ({ etiqueta, p: suma[i] / modelo.arboles.length, motor: 'RF' }))
    .sort((a, b) => b.p - a.p)
}

export async function predecirBosqueWeb(cuadro: CuadroCrudo): Promise<Candidato[]> {
  const rasgos = normalizarManoRF(cuadro.manos)
  if (!rasgos) return []
  carga ??= fetch(rutaPublica('model/rf_8011.json')).then(async (respuesta) => {
    if (!respuesta.ok) throw new Error('No se pudo cargar el bosque.')
    const modelo: ModeloWeb = await respuesta.json()
    if (modelo.version !== 1) throw new Error('Formato de bosque incompatible.')
    return modelo
  }).catch((error: unknown) => {
    carga = undefined
    throw error
  })
  const modelo = await carga
  const ampliado = predecir(modelo.ampliado, rasgos)
  if (AGREGADAS.has(ampliado[0].etiqueta) && ampliado[0].p >= .7) {
    return ampliado.filter(({ etiqueta }) => etiqueta !== 'T')
  }
  return predecir(modelo.legado, rasgos)
}
