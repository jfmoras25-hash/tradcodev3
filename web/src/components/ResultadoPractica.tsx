export function ResultadoPractica({ objetivo, detectada, confianza, detalle, mensaje, acierto }: {
  objetivo: string
  detectada?: string
  confianza?: number
  detalle?: string
  mensaje: string
  acierto?: boolean
}) {
  const porcentaje = confianza === undefined ? undefined : Math.round(confianza * 100)
  return (
    <section className="lectura-practica" aria-label="Resultado de tu práctica">
      <p className="lectura-objetivo">Seña a practicar: <strong>{objetivo}</strong></p>
      <div className="lectura-detectada">
        <span>Seña detectada</span>
        <strong>{detectada ?? '—'}</strong>
        {detalle && <span>{detalle}</span>}
      </div>
      <div className="lectura-confianza">
        <span>Confianza</span>
        <strong>{porcentaje === undefined ? '—' : `${porcentaje}%`}</strong>
      </div>
      {porcentaje !== undefined && <meter min={0} max={100} value={porcentaje} aria-label="Confianza de la predicción" />}
      <p className="lectura-mensaje" data-acierto={acierto || undefined} role="status">{mensaje}</p>
    </section>
  )
}
