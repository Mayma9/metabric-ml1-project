import { afterEach, describe, expect, it, vi } from 'vitest'
import { predict, readValidationErrors } from '../api.js'
import { parseCsv, rowToValues, toCsv, unknownColumns } from '../csv.js'
import reference from '../data/reference.json'
import { EMPTY, EXAMPLES, checkForm, columnLabel, columnValue, toPatient } from '../fields.js'
import { shareBelow, toBins } from '../population.js'

afterEach(() => vi.unstubAllGlobals())

describe('form', () => {
  it('asks for the five required fields only', () => {
    expect(Object.keys(checkForm(EMPTY))).toHaveLength(5)
    expect(checkForm({ ...EMPTY, ...EXAMPLES.low })).toEqual({})
  })
  it('refuses the values that the API refuses', () => {
    const errors = checkForm({ ...EMPTY, ...EXAMPLES.low, age_at_diagnosis: '12', lymph_nodes_examined_positive: '2.5' })
    expect(errors).toEqual({ age_at_diagnosis: 'Between 18 and 110', lymph_nodes_examined_positive: 'Enter a whole number' })
  })
  it('sends numbers as numbers and leaves the empty fields out', () => {
    const patient = toPatient({ ...EMPTY, ...EXAMPLES.low, tumor_size: '14' })
    expect(patient.tumor_size).toBe(14)
    expect(patient.chemotherapy).toBe(false)
    expect(patient).not.toHaveProperty('tumor_stage')
  })
  it('translates the METABRIC names', () => {
    expect(columnLabel('pam50_+_claudin-low_subtype')).toBe('PAM50 subtype')
    expect(columnValue('pam50_+_claudin-low_subtype', 'LumB')).toBe('Luminal B')
    expect(columnValue('chemotherapy', '1')).toBe('yes')
    expect(columnValue('tumor_size', '45.0')).toBe('45 mm')
    expect(columnValue('tumor_stage', null)).toBe('not given')
  })
})

describe('population', () => {
  const bins = toBins(reference.histogram)
  it('holds every training patient', () => {
    expect(bins.reduce((sum, bin) => sum + bin.patients, 0)).toBe(reference.training_patients)
  })
  it('gives the share of patients with a lower score', () => {
    expect(shareBelow(0, bins)).toBe(0)
    expect(shareBelow(1, bins)).toBe(1)
    const small = toBins({ survived: [2, 0], died: [0, 2] })
    expect(shareBelow(0.5, small)).toBe(0.5)
    expect(shareBelow(0.75, small)).toBe(0.75)
  })
})

describe('CSV', () => {
  it('reads commas, the semicolons of Excel in French, and quotes', () => {
    const expected = [{ patient: 'a, b', tumor_size: '14,5' }]
    expect(parseCsv('patient,tumor_size\r\n"a, b","14,5"\r\n')).toEqual(expected)
    expect(parseCsv('\uFEFFpatient;tumor_size\na, b;14,5\n')).toEqual(expected)
  })
  it('gives back the patient that was written', () => {
    const [row] = parseCsv(toCsv([{ patient: '1', ...EMPTY, ...EXAMPLES.high }]))
    expect(toPatient(rowToValues(row))).toEqual(toPatient({ ...EMPTY, ...EXAMPLES.high }))
  })
  it('reports a column that does not exist', () => {
    expect(unknownColumns([{ patient: '1', tumour_size: '3' }])).toEqual(['tumour_size'])
  })
  it('does not write a formula that Excel would run', () => {
    expect(toCsv([{ patient: '=1+1' }])).toBe("patient\r\n'=1+1")
  })
})

describe('API errors', () => {
  it('finds the wrong field in the answer of FastAPI', () => {
    expect(readValidationErrors([{ loc: ['body', 'patients', 3, 'tumor_size'], msg: 'too big' }])).toEqual({ 'patients.3.tumor_size': 'too big' })
  })
  it('says how to start the API when it does not answer', async () => {
    vi.stubGlobal('fetch', () => Promise.reject(new TypeError('Failed to fetch')))
    await expect(predict({})).rejects.toThrow('python -m src.api')
  })
  it('shows the message of the API when the model is not loaded', async () => {
    vi.stubGlobal('fetch', () => Promise.resolve(new Response('{"detail":"Model not loaded"}', { status: 503 })))
    await expect(predict({})).rejects.toMatchObject({ status: 503, message: 'Model not loaded' })
  })
})
