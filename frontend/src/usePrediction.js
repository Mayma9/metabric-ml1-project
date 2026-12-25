import { useEffect, useState } from 'react'
import { predict } from './api.js'
import { checkForm, toPatient } from './fields.js'

const DELAY = 250 // ms without typing before the API is called

/** Asks the API for a new prediction each time the form changes. */
export function usePrediction(values) {
  const [state, setState] = useState({ prediction: null, error: null, loading: false })
  const wrong = Object.keys(checkForm(values))
  const complete = wrong.length === 0
  const request = complete ? JSON.stringify(toPatient(values)) : null

  useEffect(() => {
    if (!request) {
      setState({ prediction: null, error: null, loading: false })
      return
    }
    const controller = new AbortController() // cancels the old request, so a late answer never replaces a newer one
    const timer = setTimeout(async () => {
      setState((old) => ({ ...old, loading: true }))
      try {
        const prediction = await predict(JSON.parse(request), controller.signal)
        setState({ prediction, error: null, loading: false })
      } catch (error) {
        if (error.name !== 'AbortError') setState({ prediction: null, error, loading: false })
      }
    }, DELAY)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [request])

  return { ...state, invalid: wrong.some((name) => values[name] !== '') }
}
