// Calls to the FastAPI server (src/api/main.py).

// `npm run dev` runs on port 5173, so it needs the full address. The built interface is served by the API itself.
const BASE = import.meta.env.DEV ? 'http://127.0.0.1:8001' : ''

/** An error with a sentence for the user and, for a wrong value, the name of each wrong field. */
export class ApiError extends Error {
  constructor(message, status = 0, fields = {}) {
    super(message)
    this.status = status
    this.fields = fields
  }
}

/** FastAPI describes each wrong value with its position: ["body", "tumor_size"] or ["body", "patients", 3, "tumor_size"]. */
export function readValidationErrors(detail) {
  const fields = {}
  for (const { loc, msg } of detail) fields[loc.slice(1).join('.')] = msg
  return fields
}

async function call(path, options) {
  let response
  try {
    response = await fetch(BASE + path, options)
  } catch (error) {
    if (error.name === 'AbortError') throw error
    throw new ApiError('The API does not answer. Start it with: python -m src.api')
  }
  const body = await response.json().catch(() => null)
  if (response.ok) return body
  if (response.status === 422 && Array.isArray(body?.detail)) {
    throw new ApiError('Some values are not accepted.', 422, readValidationErrors(body.detail))
  }
  throw new ApiError(body?.detail ?? `The API answered with error ${response.status}.`, response.status)
}

function post(path, data, signal) {
  return call(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
    signal,
  })
}

export const getHealth = () => call('/health')
export const predict = (patient, signal) => post('/predict', patient, signal)
export const predictBatch = (patients) => post('/predict_batch', { patients })
