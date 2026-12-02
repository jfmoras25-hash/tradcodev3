import { useEffect, useRef, useState } from 'react'
import type { Clasificador } from '../lib/clasificador'
import { LETRAS_DE_SECUENCIA, predecirBosque, seleccionarCandidatos, type Candidato, type ModoReconocimiento } from '../lib/reconocimientoHibrido'
import type { Ajustes } from './useAjustes'
import type { Vision } from './useVision'

export interface EstadoReconocedor {
  estado: 'inactivo' | 'sin-manos' | 'reconociendo' | 'error'
  top: Candidato[]
  probs: Float32Array | null
  progreso: number // 0..1, cuánto falta para confirmar la seña actual
}

const INICIAL: EstadoReconocedor = { estado: 'inactivo', top: [], probs: null, progreso: 0 }

/**
 * Clasifica la ventana de cuadros ~10 veces por segundo, suaviza las
 * probabilidades y "confirma" una seña cuando se mantiene por encima del
 * umbral durante `sostenerMs`. Para repetir la misma seña hay que bajar la
 * mano o cambiar de seña.
 */
export function useReconocedor(
  vision: Vision,
  clf: Clasificador | null,
  ajustes: Ajustes,
  activo: boolean,
  alConfirmar: (etiqueta: string, confianza: number) => void,
  modo: ModoReconocimiento = 'general',
  usarBosque = true,
): EstadoReconocedor {
  const [estado, setEstado] = useState<EstadoReconocedor>(INICIAL)
  const confirmarRef = useRef(alConfirmar)
  const ajustesRef = useRef(ajustes)
  useEffect(() => {
    confirmarRef.current = alConfirmar
    ajustesRef.current = ajustes
  })

  useEffect(() => {
    if (!activo || !clf || vision.estado !== 'listo') {
      setEstado(INICIAL)
      return
    }
    const etiquetas = clf.config.etiquetas
    const T = clf.config.seq_len
    const inicioModo = performance.now()
    const abortarBosque = new AbortController()
    setEstado(INICIAL)
    let ocupado = false
    let cancelado = false
    let ema: Float32Array | null = null
    let cand = { etiqueta: '', desde: 0 }
    let confirmada = false
    let ultimaLetra = ''
    let consultandoBosque = false
    let cicloManos = 0
    let ultimoBosque: { instante: number; candidatos: Candidato[] } | undefined

    const id = window.setInterval(async () => {
      const a = ajustesRef.current
      const ahora = performance.now()
      const vigenciaManos = modo === 'deletreo' ? 600 : 400
      if (modo !== 'general' && ahora - inicioModo < a.ventanaMs) return
      if (!vision.buffer.hayManos(ahora, vigenciaManos)) {
        if (ocupado) return
        ema = null
        cand = { etiqueta: '', desde: ahora }
        confirmada = false
        ultimaLetra = ''
        cicloManos++
        ultimoBosque = undefined
        setEstado({ estado: 'sin-manos', top: [], probs: null, progreso: 0 })
        return
      }
      const actual = (modo === 'palabras' || (modo === 'deletreo' && usarBosque))
        ? vision.buffer.rango(ahora - vigenciaManos, ahora).findLast((cuadro) => cuadro.manos.some(Boolean))
        : undefined
      if (actual && !consultandoBosque) {
        const ciclo = cicloManos
        consultandoBosque = true
        void predecirBosque(actual, abortarBosque.signal).then((candidatos) => {
          if (!cancelado && ciclo === cicloManos) ultimoBosque = { instante: ahora, candidatos }
        }).finally(() => { consultandoBosque = false })
      }
      if (ocupado) return
      const cuadros = vision.buffer.muestrear(T, a.ventanaMs, ahora)
      if (!cuadros) return
      ocupado = true
      try {
        const p = await clf.predecir(cuadros, vision.aspectRef.current)
        if (cancelado) return
        if (!ema) ema = Float32Array.from(p)
        else for (let i = 0; i < p.length; i++) ema[i] = 0.5 * ema[i] + 0.5 * p[i]
        let mejorActual = 0
        for (let i = 1; modo === 'deletreo' && i < p.length; i++) {
          if (p[i] > p[mejorActual]) mejorActual = i
        }
        const evidenciaDeSecuencia = modo === 'deletreo' && p[mejorActual] >= a.umbral
          && LETRAS_DE_SECUENCIA.has(etiquetas[mejorActual])
        const puntuaciones = evidenciaDeSecuencia ? p : ema
        const orden = Array.from(puntuaciones.keys()).sort((i, j) => puntuaciones[j] - puntuaciones[i])
        const gru = orden.map((i): Candidato => ({ etiqueta: etiquetas[i], p: puntuaciones[i], motor: 'GRU' }))
        const bosque = ultimoBosque && Math.abs(ahora - ultimoBosque.instante) <= vigenciaManos
          ? ultimoBosque.candidatos : []
        const { mejor, alternativas } = seleccionarCandidatos(gru, bosque, modo, a.umbral)
        const etiqueta = mejor?.etiqueta ?? ''
        const pm = mejor?.p ?? 0
        if (etiqueta !== cand.etiqueta) {
          cand = { etiqueta, desde: ahora }
          confirmada = false
        }
        if (pm < a.umbral) cand.desde = ahora
        const secuencia = modo === 'deletreo' && mejor?.motor === 'GRU' && LETRAS_DE_SECUENCIA.has(etiqueta)
        const espera = secuencia ? Math.min(a.sostenerMs, 180) : a.sostenerMs
        const repetida = modo === 'deletreo' && etiqueta !== '' && etiqueta === ultimaLetra
        const progreso = confirmada || repetida ? 1 : Math.min(1, (ahora - cand.desde) / espera)
        if (mejor && !confirmada && !repetida && pm >= a.umbral && ahora - cand.desde >= espera) {
          confirmada = true
          ultimaLetra = etiqueta
          confirmarRef.current(etiqueta, pm)
        }
        setEstado({
          estado: 'reconociendo',
          top: alternativas,
          probs: Float32Array.from(ema),
          progreso,
        })
      } catch {
        window.clearInterval(id)
        if (!cancelado) setEstado({ ...INICIAL, estado: 'error' })
      } finally {
        ocupado = false
      }
    }, 100)
    return () => {
      cancelado = true
      abortarBosque.abort()
      window.clearInterval(id)
    }
  }, [activo, clf, vision.estado, vision.buffer, vision.aspectRef, modo, usarBosque])

  return estado
}
