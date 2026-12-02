import { describe, expect, it } from 'vitest'
import config from '../../public/model/config.json'
import { tipoSena } from './clasificador'
import { LETRAS_RF, seleccionarCandidatos, type Candidato } from './reconocimientoHibrido'

const gru = (etiqueta: string, p = 0.8): Candidato => ({ etiqueta, p, motor: 'GRU' })
const rf = (etiqueta: string, p = 0.81): Candidato => ({ etiqueta, p, motor: 'RF' })

describe('selección entre GRU y Random Forest', () => {
  it('prefiere el bosque para sus quince letras activas cuando pasa el umbral', () => {
    expect([...LETRAS_RF]).toEqual([...'ABCDEFIKLMNOPQR'])
    for (const e of LETRAS_RF) {
      expect(seleccionarCandidatos([gru(e, 0.99)], [rf(e)], 'deletreo', 0.7).mejor).toEqual(rf(e))
    }
  })

  it('requiere coincidencia para R y conserva una letra nueva de la GRU si el bosque no la ofrece', () => {
    const n = gru('N')
    expect(seleccionarCandidatos([n], [rf('R', 0.99), rf('N', 0.01)], 'deletreo', 0.7).mejor).toBe(n)
    expect(seleccionarCandidatos([n], [rf('M', 0.99)], 'deletreo', 0.7).mejor).toBe(n)
    expect(seleccionarCandidatos([gru('R', 0.51)], [rf('R')], 'deletreo', 0.7).mejor).toEqual(rf('R'))
  })

  it('deja pasar G, H, J y Z con evidencia de la GRU y utiliza el RF si esa evidencia es débil', () => {
    for (const letra of 'GHJZ') {
      const enMovimiento = gru(letra, 0.84)
      expect(seleccionarCandidatos([enMovimiento], [rf('A', 0.99)], 'deletreo', 0.7).mejor).toBe(enMovimiento)
      expect(seleccionarCandidatos([gru(letra, 0.44)], [rf('A', 0.99)], 'deletreo', 0.7).mejor?.motor).toBe('RF')
    }
  })

  it('confirma BIEN y MAL como palabras y nunca como letras', () => {
    for (const etiqueta of ['BIEN', 'MAL']) {
      const gesto = rf(etiqueta, 0.95)
      expect(seleccionarCandidatos([gru('M')], [gesto], 'palabras', 0.7).mejor).toBe(gesto)
      expect(seleccionarCandidatos([gru('M')], [gesto], 'deletreo', 0.7).mejor).toBeUndefined()
      expect(seleccionarCandidatos([gru('H')], [gesto], 'deletreo', 0.7).mejor?.etiqueta).toBe('H')
      expect(seleccionarCandidatos([gru('HOLA')], [gesto], 'palabras', 0.7).mejor?.etiqueta).toBe('HOLA')
    }
  })

  it('mantiene las 27 letras de la GRU, incluso frente a un bosque confiado', () => {
    const letras = config.etiquetas.filter((e) => tipoSena(e) === 'letra')
    expect(letras).toHaveLength(27)
    for (const e of letras) {
      const candidato = gru(e)
      expect(seleccionarCandidatos([candidato], [], 'deletreo', 0.7).mejor).toBe(candidato)
      if (!LETRAS_RF.has(e)) {
        expect(seleccionarCandidatos([candidato], [rf('A', 0.99)], 'deletreo', 0.7).mejor).toBe(candidato)
      }
    }
  })

  it('usa la GRU si el bosque está bajo el umbral o gana BIEN o MAL', () => {
    for (const bosque of [[rf('A', 0.69)], [rf('BIEN'), rf('A', 0.19)], [rf('MAL')]]) {
      expect(seleccionarCandidatos([gru('B')], bosque, 'deletreo', 0.7).mejor).toEqual(gru('B'))
    }
  })

  it('conserva todas las palabras y números de la GRU activa', () => {
    const otras = config.etiquetas.filter((e) => tipoSena(e) !== 'letra')
    expect(otras).toHaveLength(20)
    expect(otras).toEqual(expect.arrayContaining(['HOLA', 'BUENAS', 'TARDES', 'NOMBRE']))
    for (const etiqueta of otras) {
      const palabra = gru(etiqueta)
      const salida = seleccionarCandidatos([palabra, gru('A', 0.1)], [rf('A')], 'palabras', 0.7)
      expect(salida).toEqual({ mejor: palabra, alternativas: [palabra] })
    }
  })

  it('se abstiene si el ganador está fuera del modo y conserva el modo general', () => {
    expect(seleccionarCandidatos([gru('A'), gru('HOLA', 0.19)], [], 'palabras', 0.7).mejor).toBeUndefined()
    expect(seleccionarCandidatos([gru('HOLA'), gru('A', 0.19)], [rf('BIEN')], 'deletreo', 0.7).mejor).toBeUndefined()
    expect(seleccionarCandidatos([gru('A')], [rf('B')], 'general', 0.7).mejor).toEqual(gru('A'))
  })
})
