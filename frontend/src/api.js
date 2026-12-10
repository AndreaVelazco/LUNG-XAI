const BASE = import.meta.env.VITE_API_URL ?? ''

export const MAX_MB = 10
export const TIPOS = ['image/png', 'image/jpeg']

async function leerError(res) {
  try {
    const j = await res.json()
    if (typeof j.detail === 'string') return j.detail
    if (Array.isArray(j.detail)) return 'La solicitud no es válida.'
  } catch { /* respuesta sin JSON */ }
  return `Error del servidor (${res.status}).`
}

export async function analizar(archivo, claseObjetivo = null, signal) {
  const form = new FormData()
  form.append('archivo', archivo)
  const q = claseObjetivo === null ? '' : `?clase_objetivo=${claseObjetivo}`
  let res
  try {
    res = await fetch(`${BASE}/api/analizar${q}`, { method: 'POST', body: form, signal })
  } catch (e) {
    if (e.name === 'AbortError') throw e
    throw new Error('No se pudo conectar con el servidor. Verifica que la API esté en ejecución.')
  }
  if (!res.ok) throw new Error(await leerError(res))
  return res.json()
}

export async function obtenerInfo() {
  const res = await fetch(`${BASE}/api/info`)
  if (!res.ok) throw new Error('info')
  return res.json()
}
