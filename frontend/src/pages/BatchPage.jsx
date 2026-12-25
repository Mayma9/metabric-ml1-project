import { useState } from 'react'
import { predictBatch } from '../api.js'
import { download, parseCsv, rowToValues, toCsv, unknownColumns } from '../csv.js'
import { EMPTY, EXAMPLES, checkForm, getField, toPatient } from '../fields.js'
import { percent } from '../population.js'

const LIMIT = 1000 // the API accepts 1,000 patients in one request
const TEMPLATE = [['example-1', EXAMPLES.low], ['example-2', EXAMPLES.high]].map(([patient, values]) => ({ patient, ...EMPTY, ...values }))

/** "4.tumor_size" (position in the list, field) as a sentence with the line number of the file. */
function errorLine(key, message) {
  const [index, name] = key.split('.').slice(-2)
  return `Patient ${Number(index) + 1}, ${getField(name)?.label ?? name}: ${message}`
}

function readFile(text) {
  const rows = parseCsv(text)
  if (rows.length === 0) throw new Error('This file has no patient.')
  if (rows.length > LIMIT) throw new Error(`This file has ${rows.length} patients; the limit is ${LIMIT}.`)
  const unknown = unknownColumns(rows)
  if (unknown.length > 0) throw new Error(`Unknown columns: ${unknown.join(', ')}. Use the names of the template.`)
  const patients = rows.map((row, i) => ({ id: row.patient || String(i + 1), values: rowToValues(row) }))
  const problems = patients.flatMap(({ values }, i) => Object.entries(checkForm(values)).map(([name, message]) => errorLine(`${i}.${name}`, message)))
  return { patients, problems }
}

export default function BatchPage({ onOpen }) {
  const [results, setResults] = useState(null)
  const [problems, setProblems] = useState([])
  const [loading, setLoading] = useState(false)

  async function run(text) {
    setResults(null)
    setProblems([])
    setLoading(true)
    try {
      const file = readFile(text)
      if (file.problems.length > 0) return setProblems(file.problems)
      const { predictions } = await predictBatch(file.patients.map(({ values }) => toPatient(values)))
      setResults(file.patients.map((patient, i) => ({ ...patient, ...predictions[i] })).sort((a, b) => b.risk_score - a.risk_score))
    } catch (error) {
      const fields = Object.entries(error.fields ?? {})
      setProblems(fields.length > 0 ? fields.map(([key, message]) => errorLine(key, message)) : [error.message])
    } finally {
      setLoading(false)
    }
  }

  async function choose(event) {
    const [file] = event.target.files
    event.target.value = '' // lets the user choose the same file again after a correction
    if (file) await run(await file.text())
  }

  const exported = () => results.map((row) => ({
    patient: row.id, risk_score: row.risk_score.toFixed(4), risk_group: row.risk_group,
    observed_death_rate: row.observed_death_rate.toFixed(3), npi: row.npi, missing_fields: row.missing_fields.length,
  }))
  const count = (group) => results.filter((row) => row.risk_group === group).length

  return (
    <>
      <div className="band-title"><h1>Rank a list of patients</h1></div>
      <div className="sheet">
        <p className="lead">One line per patient, up to {LIMIT.toLocaleString('en')}. The five needed columns must be filled; the others can stay empty. The file is read here and sent only to your local API.</p>
        <div className="actions">
          <label className="button main">Choose a CSV file<input type="file" accept=".csv,text/csv" onChange={choose} /></label>
          <button type="button" onClick={() => download('prognogen_template.csv', toCsv(TEMPLATE))}>Download the template</button>
          <button type="button" onClick={() => run(toCsv(TEMPLATE))}>Try the template</button>
        </div>
        <div aria-live="polite">
          {loading && <p>Scoring…</p>}
          {problems.length > 0 && (
            <div className="message error">
              <h2>Nothing was scored</h2>
              <ul>{problems.slice(0, 8).map((problem) => <li key={problem}>{problem}</li>)}</ul>
              {problems.length > 8 && <p>and {problems.length - 8} more.</p>}
            </div>
          )}
        </div>
        {results && (
          <>
            <div className="table-head">
              <h2>{results.length} patients: {count('high')} high, {count('medium')} medium, {count('low')} low</h2>
              <button type="button" onClick={() => download('prognogen_results.csv', toCsv(exported()))}>Download the results</button>
            </div>
            <div className="scroll">
              <table className="ranking">
                <thead><tr><th>Patient</th><th>Score</th><th>Group</th><th>Died in this group</th><th>NPI</th><th>Empty fields</th><th><span className="hidden">Details</span></th></tr></thead>
                <tbody>
                  {results.map((row, i) => (
                    <tr key={`${row.id}-${i}`}>
                      <td>{row.id}</td>
                      <td><span className="score-bar"><i className={row.risk_group} style={{ width: `${row.risk_score * 100}%` }} /></span><span className="mono">{row.risk_score.toFixed(3)}</span></td>
                      <td>{row.risk_group}</td>
                      <td>{percent(row.observed_death_rate)}</td>
                      <td className="mono">{row.npi.toFixed(2)}</td>
                      <td>{row.missing_fields.filter((name) => name !== 'cohort').length}</td>
                      <td><button type="button" className="quiet" onClick={() => onOpen(row.values)}>Explain</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </>
  )
}
