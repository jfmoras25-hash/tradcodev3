import { describe, expect, it } from 'vitest'
import { confirmarParte, pasosDisponibles, SALUDOS } from './saludos'

describe('práctica de saludos con las etiquetas reales de la GRU', () => {
  const etiquetas = ['HOLA', 'ADIOS', 'BUENAS', 'DIAS', 'TARDES', 'NOCHES']

  it('usa una clase completa cuando está disponible', () => {
    expect(pasosDisponibles(SALUDOS[0], etiquetas)).toEqual(['HOLA'])
    expect(pasosDisponibles(SALUDOS[4], etiquetas)).toEqual(['ADIOS'])
    expect(pasosDisponibles(SALUDOS[1], [...etiquetas, 'BUENOS_DIAS'])).toEqual(['BUENOS_DIAS'])
    expect(pasosDisponibles(SALUDOS[4], ['HOLA'])).toEqual([])
  })

  it('solo ofrece prácticas compuestas cuando existen ambas etiquetas', () => {
    expect(SALUDOS.slice(1, 4).map((saludo) => pasosDisponibles(saludo, etiquetas))).toEqual([
      ['BUENAS', 'DIAS'], ['BUENAS', 'TARDES'], ['BUENAS', 'NOCHES'],
    ])
    expect(pasosDisponibles(SALUDOS[2], ['TARDES'])).toEqual([])
  })

  it('confirma una sola etiqueta o dos en orden dentro de la misma sesión', () => {
    const pasos = ['BUENAS', 'TARDES']
    expect(confirmarParte(pasos, 'TARDES', -Infinity, 100)).toBe('otra')
    expect(confirmarParte(pasos, 'BUENAS', -Infinity, 100)).toBe('parte')
    expect(confirmarParte(pasos, 'NOCHES', 100, 120)).toBe('otra')
    expect(confirmarParte(pasos, 'TARDES', 100, 3000)).toBe('completo')
    expect(confirmarParte(pasos, 'TARDES', 100, 8101)).toBe('otra')
    expect(confirmarParte(['HOLA'], 'HOLA', -Infinity, 100)).toBe('completo')
    expect(confirmarParte([], 'ADIOS', -Infinity, 100)).toBe('inicio')
  })
})
