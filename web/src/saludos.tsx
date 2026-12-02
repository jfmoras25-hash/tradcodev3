import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Visor } from './components/Visor'
import { ResultadoPractica } from './components/ResultadoPractica'
import { AJUSTES_INICIALES } from './hooks/useAjustes'
import { useClasificador } from './hooks/useClasificador'
import { useReconocedor } from './hooks/useReconocedor'
import { useVision } from './hooks/useVision'
import { rutaPublica } from './lib/rutas'
import { nombreSena, tipoSena } from './lib/clasificador'
import { confirmarParte, guardarPractica, leerPracticas, pasosDisponibles, PAUSA_ENTRE_PARTES_MS, SALUDOS, videoPara } from './lib/saludos'
import './tradcode.css'

const parametro = new URLSearchParams(location.search).get('leccion')
const indice = Math.max(0, SALUDOS.findIndex(({ id }) => id === parametro))
const leccion = SALUDOS[indice]
const anterior = SALUDOS[indice - 1]
const siguiente = SALUDOS[indice + 1]
const enlace = (id: string) => `saludos.html?leccion=${id}`
const carpeta = 'videos/saludos/'

function Demostracion() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const [catalogo, setCatalogo] = useState<unknown>(null)
  const [cargando, setCargando] = useState(true)
  const [error, setError] = useState('')
  const [falloVideo, setFalloVideo] = useState(false)
  const video = videoPara(catalogo, leccion.id)
  const urlVideo = video && rutaPublica(carpeta + video.archivo)
  const poster = rutaPublica(`${carpeta}${leccion.id}.jpg`)

  useEffect(() => {
    const control = new AbortController()
    async function cargar() {
      try {
        const respuesta = await fetch(rutaPublica(`${carpeta}catalogo.json`), { signal: control.signal })
        if (!respuesta.ok) throw new Error()
        setCatalogo(await respuesta.json())
      } catch {
        if (!control.signal.aborted) setError('No se pudo consultar el catálogo de videos.')
      } finally {
        if (!control.signal.aborted) setCargando(false)
      }
    }
    void cargar()
    return () => control.abort()
  }, [])

  async function reproducir(repetir: boolean) {
    const elemento = videoRef.current
    if (!elemento) return
    setError('')
    try {
      if (repetir) elemento.currentTime = 0
      await elemento.play()
    } catch {
      setError('No se pudo reproducir. Prueba los controles del video.')
    }
  }

  return (
    <section className="panel-practica" aria-labelledby="titulo-video">
      <div className="titulo-panel"><h2 id="titulo-video">Observa la seña</h2></div>
      <div className="visor-modelo visor-saludos">
        {urlVideo && !falloVideo ? (
          <video className="video-saludo" ref={videoRef} src={urlVideo}
            controls playsInline preload="metadata" poster={poster} aria-label={`Demostración de ${leccion.nombre} en LSC`}
            onError={() => setFalloVideo(true)} />
        ) : (
          <div className="referencia-saludo" role="status">
            <img src={poster} alt={`Fotograma de ${leccion.nombre} en LSC`} />
            <span>{cargando ? 'Cargando demostración…' : 'Referencia estática. El video no pudo reproducirse.'}</span>
          </div>
        )}
      </div>
      {urlVideo && !falloVideo && <div className="controles-video" aria-label="Controles de la demostración">
        <button type="button" onClick={() => void reproducir(false)}>Reproducir</button>
        <button type="button" onClick={() => videoRef.current?.pause()}>Pausar</button>
        <button type="button" onClick={() => void reproducir(true)}>Repetir desde el inicio</button>
      </div>}
      {video && <p className="credito-video">{video.credito}</p>}
      {error && <p role="status">{error}</p>}
      <p className="ayuda-panel"><strong>Qué observar.</strong> {leccion.observar}</p>
    </section>
  )
}

function LeccionSaludo() {
  const [practicas, setPracticas] = useState(leerPracticas)
  const [camara, setCamara] = useState(false)
  const [ajustes, setAjustes] = useState(AJUSTES_INICIALES)
  const [mensaje, setMensaje] = useState('')
  const [acierto, setAcierto] = useState(false)
  const desde = useRef(-Infinity)
  const temporizador = useRef<number | undefined>(undefined)
  const aciertoActual = useRef(false)
  const vision = useVision(ajustes.mostrarPuntos, camara, true)
  const { clf, estado: estadoModelo } = useClasificador()
  const pasos = pasosDisponibles(leccion, clf?.config.etiquetas ?? [])
  const nombre = (etiqueta: string) => etiqueta === 'ADIOS' ? 'ADIÓS' : nombreSena(clf?.config, etiqueta)

  useEffect(() => () => window.clearTimeout(temporizador.current), [])

  function limpiarIntento() {
    window.clearTimeout(temporizador.current)
    desde.current = -Infinity
    aciertoActual.current = false
    setAcierto(false)
    setMensaje('')
  }

  function confirmar(etiqueta: string) {
    if (aciertoActual.current) return
    const ahora = performance.now()
    const resultado = confirmarParte(pasos, etiqueta, desde.current, ahora)
    if (resultado === 'inicio') return
    window.clearTimeout(temporizador.current)
    if (resultado === 'parte') {
      desde.current = ahora
      setMensaje(`${nombre(etiqueta)} confirmado. Sigue con ${nombre(pasos[1])}.`)
      temporizador.current = window.setTimeout(() => {
        desde.current = -Infinity
        setMensaje('Se acabó el tiempo entre las dos partes. Prueba otra vez.')
      }, PAUSA_ENTRE_PARTES_MS)
      return
    }
    desde.current = -Infinity
    if (resultado === 'otra') {
      setMensaje(`Detecté ${nombre(etiqueta)}. Intenta ${pasos.length > 1 ? nombre(pasos[0]) : leccion.nombre}.`)
      return
    }
    aciertoActual.current = true
    setAcierto(true)
    setPracticas((actuales) => actuales.includes(leccion.id) ? actuales : [...actuales, leccion.id])
    const guardada = guardarPractica(leccion.id)
    setMensaje(guardada ? '¡Felicitaciones! Completaste esta lección.' : '¡Felicitaciones! El navegador no pudo guardar el avance.')
  }

  const reconocimiento = useReconocedor(vision, clf, ajustes, camara, confirmar, 'general', false)
  const senal = reconocimiento.top[0]
  const tipo = senal ? { letra: 'Letra', numero: 'Número', palabra: 'Palabra o seña' }[tipoSena(senal.etiqueta)] : ''
  const cobertura = clf && pasos.length === 0 ? 'La GRU de esta versión no incluye esta seña.' : ''
  const estado = !camara ? 'Activa la cámara para practicar.'
    : vision.estado === 'error' ? 'No se pudo iniciar la cámara.'
      : estadoModelo || (reconocimiento.estado === 'error' ? 'Falló el reconocimiento. Apaga y vuelve a activar la cámara.'
        : mensaje || (reconocimiento.estado === 'sin-manos' ? 'Coloca las manos dentro del cuadro.'
          : senal && senal.p < ajustes.umbral ? 'Seña sin confirmar. Intenta de nuevo.'
            : 'Esperando una seña…'))

  return (
    <>
      <header className="encabezado-leccion">
        <a className="volver-abecedario" href="aprendizaje.html">← Volver a Aprendizaje</a>
        <div className="saludo-resumen">
          <p className="etiqueta">SALUDOS Y DESPEDIDAS · LECCIÓN {indice + 1} DE {SALUDOS.length}</p>
          <h1>{leccion.nombre}</h1>
          <p>{leccion.contexto}</p>
        </div>
        <nav className="ruta-saludos" aria-label="Lecciones de saludos">
          <ol>
            {SALUDOS.map((saludo) => (
              <li key={saludo.id}>
                <a href={enlace(saludo.id)} aria-current={saludo.id === leccion.id ? 'page' : undefined}>
                  {saludo.nombre}
                  {practicas.includes(saludo.id) && <span aria-label="Lección completada"> ✓</span>}
                </a>
              </li>
            ))}
          </ol>
        </nav>
      </header>

      <section className="zona-practica" aria-label="Demostración y práctica con cámara">
        <Demostracion />
        <section className="panel-practica" aria-labelledby="titulo-camara-saludos">
          <div className="titulo-panel"><h2 id="titulo-camara-saludos">Practica la seña</h2></div>
          <ResultadoPractica objetivo={leccion.nombre} detectada={senal && nombre(senal.etiqueta)}
            confianza={senal?.p} detalle={tipo} mensaje={estado} acierto={acierto} />
          <Visor vision={vision} espejo={ajustes.espejo} clase="visor-camara" />
          <div className="ajustes-saludos">
            <button type="button" onClick={() => { limpiarIntento(); setCamara(!camara) }}>
              {camara ? 'Apagar cámara' : 'Activar cámara'}
            </button>
            <label><input type="checkbox" checked={ajustes.mostrarPuntos}
              onChange={(e) => setAjustes({ ...ajustes, mostrarPuntos: e.target.checked })} /> Mostrar puntos</label>
            <label><input type="checkbox" checked={ajustes.espejo}
              onChange={(e) => setAjustes({ ...ajustes, espejo: e.target.checked })} /> Espejo</label>
          </div>
          <p className="ayuda-panel seguimiento-saludos">
            <span>Manos: {vision.manos}</span>
            <span>Cuerpo: {vision.presencia.cuerpo ? 'visible' : '—'}</span>
            <span>Rostro: {vision.presencia.rostro ? 'visible' : '—'}</span>
          </p>
          <p className="ayuda-panel">Encuadra tu rostro, el torso y las manos.</p>
          {cobertura && <p className="ayuda-panel">{cobertura} Aún puedes usar la cámara.</p>}
          {pasos.length > 1 && <p className="ayuda-panel">Para completar esta práctica, confirma en orden: {pasos.map(nombre).join(' → ')}.</p>}
          {acierto && <button type="button" className="reintentar-saludo" onClick={limpiarIntento}>Volver a practicar</button>}
        </section>
      </section>

      <nav className="navegacion-lecciones pasos-saludo" aria-label="Anterior y siguiente">
        {anterior && <a rel="prev" href={enlace(anterior.id)}>← {anterior.nombre}</a>}
        {siguiente && <a rel="next" href={enlace(siguiente.id)}>{siguiente.nombre} →</a>}
        {!siguiente && <a className="paso-siguiente" href="aprendizaje.html">Volver a Aprendizaje →</a>}
      </nav>
    </>
  )
}

document.title = `${leccion.nombre} · Saludos y despedidas | TRADCODE`
createRoot(document.getElementById('root')!).render(<LeccionSaludo />)
