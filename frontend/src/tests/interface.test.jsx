import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import App from '../App.jsx'

const ANSWER = {
  risk_score: 0.841, risk_group: 'high', observed_death_rate: 0.513, at_risk: true, npi: 6.9,
  explanation: [
    { feature: 'nottingham_prognostic_index', value: '6.9', contribution: 0.529, effect: 'raises the score' },
    { feature: 'chemotherapy', value: '1', contribution: 0.38, effect: 'raises the score' },
  ],
  missing_fields: ['mutation_count', 'cohort'],
}
const json = (data, status = 200) => Promise.resolve(new Response(JSON.stringify(data), { status }))
let answer

beforeEach(() => {
  window.location.hash = ''
  window.scrollTo = () => {}
  answer = () => json(ANSWER)
  vi.stubGlobal('fetch', vi.fn((url, options) => {
    if (url.endsWith('/health')) return json({ model_loaded: true })
    if (url.endsWith('/predict_batch')) return json({ count: 2, predictions: [{ ...ANSWER, risk_score: 0.2, risk_group: 'low' }, ANSWER] })
    return answer(JSON.parse(options.body))
  }))
})
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

it('does not call the model before the five values are filled', async () => {
  render(<App />)
  await userEvent.type(screen.getByLabelText('Tumour size'), '20')
  expect(screen.getByText('Waiting for a patient')).toBeTruthy()
  expect(fetch.mock.calls.every(([url]) => url.endsWith('/health'))).toBe(true)
})

it('shows the group, the observed rate and the warning about treatments', async () => {
  render(<App />)
  await userEvent.click(screen.getByText('Large tumour'))
  expect(await screen.findByText('High-risk group')).toBeTruthy()
  expect(screen.getByText('51 of 100')).toBeTruthy()
  expect(screen.getByText(/not a probability/)).toBeTruthy()
  expect(screen.getByText(/does not mean that the treatment is harmful/)).toBeTruthy()
})

it('asks for a correction when a value is out of range', async () => {
  render(<App />)
  await userEvent.click(screen.getByText('Large tumour'))
  await userEvent.type(screen.getByLabelText('Tumour size'), '0')
  expect(screen.getByText('Check the form')).toBeTruthy()
  expect(screen.getByText('Between 1 and 200')).toBeTruthy()
})

it('writes the error of the API next to the wrong field', async () => {
  answer = () => json({ detail: [{ loc: ['body', 'tumor_size'], msg: 'Input should be less than 200' }] }, 422)
  render(<App />)
  await userEvent.click(screen.getByText('Large tumour'))
  expect(await screen.findByText('Input should be less than 200')).toBeTruthy()
  expect(screen.getByLabelText('Tumour size').getAttribute('aria-invalid')).toBe('true')
})

it('compares with the score that was kept', async () => {
  render(<App />)
  await userEvent.click(screen.getByText('Large tumour'))
  await userEvent.click(await screen.findByText('Keep this score to compare'))
  answer = () => json({ ...ANSWER, risk_score: 0.741 })
  await userEvent.click(screen.getByRole('radio', { name: 'Luminal A' }))
  await waitFor(() => expect(screen.getByText('−0.100')).toBeTruthy())
})

it('ranks a list, highest score first, and opens one patient', async () => {
  window.location.hash = 'list'
  render(<App />)
  await userEvent.click(screen.getByText('Try the template'))
  const rows = (await screen.findAllByRole('row')).slice(1)
  expect(within(rows[0]).getByText('example-2')).toBeTruthy()
  await userEvent.click(within(rows[0]).getByText('Explain'))
  await waitFor(() => expect(screen.getByLabelText('Tumour size').value).toBe('45'))
})
