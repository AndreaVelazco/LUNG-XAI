import { useState } from 'react'

const COLORES = { 'Normal': '#2e9e6b', 'COVID-19': '#d9822b', 'Tuberculosis': '#7b5ea7', 'Neumonía': '#2f6fb5' }

export default function Resultados({ r, clases, cargando, onCambiarClase }) {
  const [opacidad, setOpacidad] = useState(100)
  const nombres = clases ? Object.entries(clases) : Object.keys(r.probabilidades).map((n, i) => [i, n])
  const ordenadas = Object.entries(r.probabilidades).sort((a, b) => b[1] - a[1])

  return (
    <section className="panel resultados" aria-live="polite">
      <h2>Resultado</h2>
      <div className="principal" style={{ borderColor: COLORES[r.clase] }}>
        <span className="clase" style={{ color: COLORES[r.clase] }}>{r.clase}</span>
        <span className="conf">{(r.confianza * 100).toFixed(1)}% de confianza</span>
      </div>

      {r.advertencias.map((a, i) => <p key={i} className="advertencia" role="alert">⚠ {a}</p>)}

      <h3>Probabilidades por clase</h3>
      <ul className="barras">
        {ordenadas.map(([n, p]) => (
          <li key={n}>
            <span className="etq">{n}</span>
            <span className="pista"><span className="relleno" style={{ width: `${p * 100}%`, background: COLORES[n] }} /></span>
            <span className="val">{(p * 100).toFixed(1)}%</span>
          </li>
        ))}
      </ul>

      <h3>Explicación visual (Grad-CAM)</h3>
      <div className="visor">
        <div className="lienzo">
          <img src={r.entrada_png} alt="Radiografía preprocesada que ve el modelo" />
          <img src={r.gradcam_png} alt={`Mapa de calor para ${r.clase_gradcam}`} style={{ opacity: opacidad / 100 }} className="superpuesta" />
        </div>
        <div className="controles">
          <label>Mapa de calor: {opacidad}%
            <input type="range" min="0" max="100" value={opacidad} onChange={(e) => setOpacidad(+e.target.value)} />
          </label>
          <label>Ver mapa para la clase:
            <select value={r.clase_gradcam} disabled={cargando}
                    onChange={(e) => onCambiarClase(nombres.find(([, n]) => n === e.target.value)[0] * 1)}>
              {nombres.map(([, n]) => <option key={n} value={n}>{n}{n === r.clase ? ' (predicha)' : ''}</option>)}
            </select>
          </label>
          <div className="leyenda" aria-label="Leyenda: azul indica poca influencia y rojo mucha influencia">
            <span>poca influencia</span><span className="degradado" /><span>mucha</span>
          </div>
        </div>
      </div>
      <p className="nota">
        Se muestra la imagen tal como la ve el modelo (contraste mejorado y solo los pulmones, si aplica).
        El mapa indica qué regiones influyeron en la decisión; no es una delimitación de la enfermedad.
      </p>

      <p className="tiempos">Tiempo total: {(r.tiempos_ms.total / 1000).toFixed(2)} s
        (preprocesamiento {r.tiempos_ms.preprocesamiento} ms · inferencia {r.tiempos_ms.inferencia} ms · Grad-CAM {r.tiempos_ms.gradcam} ms)</p>
    </section>
  )
}
