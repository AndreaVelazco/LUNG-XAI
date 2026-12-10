import { useEffect, useMemo, useRef, useState } from 'react'
import { analizar, obtenerInfo, MAX_MB, TIPOS } from './api.js'
import Resultados from './Resultados.jsx'

export default function App() {
  const [archivo, setArchivo] = useState(null)
  const [vistaPrevia, setVistaPrevia] = useState(null)
  const [resultado, setResultado] = useState(null)
  const [cargando, setCargando] = useState(false)
  const [error, setError] = useState(null)
  const [arrastrando, setArrastrando] = useState(false)
  const [info, setInfo] = useState(null)
  const abortRef = useRef(null)

  useEffect(() => { obtenerInfo().then(setInfo).catch(() => setInfo(false)) }, [])
  useEffect(() => () => { if (vistaPrevia) URL.revokeObjectURL(vistaPrevia) }, [vistaPrevia])

  function elegir(f) {
    setError(null); setResultado(null)
    if (!f) return
    if (!TIPOS.includes(f.type)) return setError('Formato no soportado. Sube una imagen PNG o JPEG.')
    if (f.size > MAX_MB * 1024 * 1024) return setError(`La imagen supera el límite de ${MAX_MB} MB.`)
    setArchivo(f); setVistaPrevia(URL.createObjectURL(f))
  }

  async function ejecutar(claseObjetivo = null) {
    if (!archivo) return
    abortRef.current?.abort()
    const ctl = new AbortController(); abortRef.current = ctl
    setCargando(true); setError(null)
    try {
      setResultado(await analizar(archivo, claseObjetivo, ctl.signal))
    } catch (e) {
      if (e.name !== 'AbortError') setError(e.message)
    } finally {
      if (abortRef.current === ctl) setCargando(false)
    }
  }

  const estadoApi = useMemo(() => {
    if (info === null) return 'Conectando…'
    if (info === false) return 'API no disponible'
    return `${info.modelo} · ${info.variante === 'pulmones' ? 'con segmentación pulmonar' : 'radiografía completa'}`
  }, [info])

  return (
    <div className="app">
      <header className="cabecera">
        <h1>LungXAI</h1>
        <p>Apoyo a la detección de enfermedades pulmonares en radiografías de tórax, con explicación visual (Grad-CAM).</p>
        <span className={`estado ${info === false ? 'mal' : ''}`}>{estadoApi}</span>
      </header>

      <div className="aviso" role="note">
        <strong>Prototipo académico.</strong> No es un dispositivo médico y no reemplaza el diagnóstico de un profesional de la salud.
      </div>

      <main>
        <section className="panel">
          <label
            className={`zona ${arrastrando ? 'activa' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setArrastrando(true) }}
            onDragLeave={() => setArrastrando(false)}
            onDrop={(e) => { e.preventDefault(); setArrastrando(false); elegir(e.dataTransfer.files?.[0]) }}
          >
            <input type="file" accept="image/png,image/jpeg" onChange={(e) => elegir(e.target.files?.[0])} />
            {vistaPrevia
              ? <img src={vistaPrevia} alt="Radiografía seleccionada" />
              : <span>Arrastra una radiografía aquí o haz clic para elegirla<br /><small>PNG o JPEG · máximo {MAX_MB} MB</small></span>}
          </label>
          {archivo && <p className="nombre">{archivo.name}</p>}
          <button className="primario" disabled={!archivo || cargando || info === false} onClick={() => ejecutar(null)}>
            {cargando ? 'Analizando…' : 'Analizar radiografía'}
          </button>
          {error && <p className="error" role="alert">{error}</p>}
        </section>

        {resultado && (
          <Resultados r={resultado} clases={info?.clases} cargando={cargando} onCambiarClase={ejecutar} />
        )}
      </main>

      <footer>Las imágenes se procesan en memoria y no se almacenan en el servidor.</footer>
    </div>
  )
}
