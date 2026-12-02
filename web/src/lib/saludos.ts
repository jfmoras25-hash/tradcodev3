interface Saludo {
  id: string
  nombre: string
  contexto: string
  observar: string
  directa: string
  pasos?: readonly [string, string]
}

export const SALUDOS: readonly Saludo[] = [
  {
    id: 'hola', nombre: 'HOLA', directa: 'HOLA',
    contexto: 'Un saludo para iniciar una conversación a cualquier hora.',
    observar: 'Mira la demostración completa. Al repetirla, observa cómo empieza y cómo termina el movimiento.',
  },
  {
    id: 'buenos-dias', nombre: 'BUENOS DÍAS', directa: 'BUENOS_DIAS', pasos: ['BUENAS', 'DIAS'],
    contexto: 'Un saludo para encontrarte con alguien por la mañana.',
    observar: 'Durante la repetición, observa la orientación de las manos y si cambia a lo largo del video.',
  },
  {
    id: 'buenas-tardes', nombre: 'BUENAS TARDES', directa: 'BUENAS_TARDES', pasos: ['BUENAS', 'TARDES'],
    contexto: 'Un saludo para encontrarte con alguien por la tarde.',
    observar: 'Repite la demostración y sigue el recorrido de las manos respecto al cuerpo.',
  },
  {
    id: 'buenas-noches', nombre: 'BUENAS NOCHES', directa: 'BUENAS_NOCHES', pasos: ['BUENAS', 'NOCHES'],
    contexto: 'Puedes usarlo al saludar por la noche o al despedirte al final del día.',
    observar: 'En la segunda reproducción, fíjate en el ritmo del movimiento y las pausas que veas.',
  },
  {
    id: 'adios', nombre: 'ADIÓS', directa: 'ADIOS',
    contexto: 'Una despedida para cerrar un encuentro o una conversación.',
    observar: 'Observa el rostro y las manos durante la demostración completa. Repítela para revisar el final.',
  },
]

export function pasosDisponibles(saludo: Saludo, etiquetas: readonly string[]): readonly string[] {
  if (etiquetas.includes(saludo.directa)) return [saludo.directa]
  return saludo.pasos?.every((etiqueta) => etiquetas.includes(etiqueta)) ? saludo.pasos : []
}

export const PAUSA_ENTRE_PARTES_MS = 8000
export type ConfirmacionSaludo = 'inicio' | 'parte' | 'completo' | 'otra'

export function confirmarParte(pasos: readonly string[], etiqueta: string, desde: number, ahora: number): ConfirmacionSaludo {
  if (pasos.length === 0) return 'inicio'
  if (pasos.length === 1) return etiqueta === pasos[0] ? 'completo' : 'otra'
  if (etiqueta === pasos[0]) return 'parte'
  if (etiqueta === pasos[1] && Number.isFinite(desde) && ahora - desde <= PAUSA_ENTRE_PARTES_MS) return 'completo'
  return 'otra'
}

const CLAVE_PRACTICAS = 'progresoTRADCODE:saludos-reconocidos'

export function leerPracticas(): string[] {
  try {
    const datos: unknown = JSON.parse(localStorage.getItem(CLAVE_PRACTICAS) ?? '[]')
    if (Array.isArray(datos)) return SALUDOS.filter(({ id }) => datos.includes(id)).map(({ id }) => id)
  } catch {
    // El navegador puede bloquear el almacenamiento local.
  }
  return []
}

export function guardarPractica(id: string): boolean {
  try {
    const nuevas = [...new Set([...leerPracticas(), id])]
    localStorage.setItem(CLAVE_PRACTICAS, JSON.stringify(nuevas))
    return true
  } catch {
    return false
  }
}

type VideoSaludo = { archivo: string; credito: string }

export function videoPara(catalogo: unknown, id: string): VideoSaludo | undefined {
  if (!catalogo || typeof catalogo !== 'object' || !Object.hasOwn(catalogo, id)) return
  const video = (catalogo as Record<string, unknown>)[id]
  if (!video || typeof video !== 'object') return
  const { archivo, credito } = video as Record<string, unknown>
  if (typeof credito !== 'string' || !credito.trim()) return
  if (typeof archivo === 'string' && /^[a-z0-9_-]+\.(mp4|webm)$/i.test(archivo)) {
    return { archivo, credito: credito.trim() }
  }
}
