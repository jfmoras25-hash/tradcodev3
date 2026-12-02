import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { PanelCapturar, SuperposicionCaptura, useCaptura } from './components/PanelCapturar'
import { Visor } from './components/Visor'
import { useVision } from './hooks/useVision'

const LETRAS = [...'ABCDEFGHIJKLMN', 'NN', ...'OPQRSTUVWXYZ']

function CapturaRF() {
  const [camara, setCamara] = useState(false)
  const [sesion, setSesion] = useState('S01')
  const vision = useVision(true, camara)
  const cap = useCaptura(vision, 1200, sesion)
  const participante = cap.persona.trim()
  const valida = /^P[0-9]{3,6}$/.test(participante) && /^S[0-9]{2,4}$/.test(sesion)
  const identidadBloqueada = cap.muestras.length > 0 || cap.fase.tipo !== 'quieto' || cap.guardando

  return (
    <section className="traductor" aria-label="Captura para Random Forest">
      <div className="traductor-camara">
        <h2>Cámara</h2>
        <Visor vision={vision} espejo>
          <SuperposicionCaptura fase={cap.fase} />
        </Visor>
        <div className="controles-traductor">
          <button onClick={() => {
            if (camara) cap.detener()
            setCamara(!camara)
          }}>{camara ? 'Apagar cámara' : 'Activar cámara'}</button>
        </div>
        <p className="ayuda" role="status">Manos detectadas: {vision.manos}</p>
      </div>
      <div className="traductor-resultados">
        <div className="formulario">
          <label>
            Sesión
            <input value={sesion} maxLength={5} placeholder="S01" disabled={identidadBloqueada}
              onChange={(e) => setSesion(e.target.value.toUpperCase())} />
          </label>
        </div>
        <p className="ayuda">
          Usa un código estable por persona, por ejemplo P001. Conserva ese código al pasar a S02.
          {valida && <> Carpeta: <code>ml/datos/capturas_rf/{participante}-{sesion}/</code></>}
        </p>
        <PanelCapturar cap={cap} etiquetasModelo={LETRAS} sesionRf={{ valida, identidadBloqueada }} />
      </div>
    </section>
  )
}

createRoot(document.getElementById('root')!).render(<CapturaRF />)
