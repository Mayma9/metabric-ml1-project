// Reading and writing the CSV files of the "Several patients" page.
import { FIELDS } from './fields.js'

/** Rows of a CSV file. Excel in French writes ";" between the columns, so both separators are accepted. */
export function parseCsv(text) {
  const clean = text.replace(/^\uFEFF/, '')
  const firstLine = clean.split(/\r?\n/, 1)[0]
  const separator = firstLine.split(';').length > firstLine.split(',').length ? ';' : ','
  const rows = [['']]
  let quoted = false
  for (let i = 0; i < clean.length; i++) {
    const char = clean[i]
    const row = rows[rows.length - 1]
    if (char === '"') {
      if (quoted && clean[i + 1] === '"') { row[row.length - 1] += '"'; i++ } else quoted = !quoted
    } else if (char === separator && !quoted) row.push('')
    else if (char === '\n' && !quoted) rows.push([''])
    else if (char !== '\r' || quoted) row[row.length - 1] += char
  }
  const [header, ...lines] = rows.map((row) => row.map((cell) => cell.trim()))
  return lines
    .filter((line) => line.some((cell) => cell !== ''))
    .map((line) => Object.fromEntries(header.map((name, i) => [name, line[i] ?? ''])))
}

const YES = ['1', 'true', 'yes', 'oui']

/** One line of the file as form values. Unknown columns are reported and not silently ignored. */
export function rowToValues(row) {
  const values = {}
  for (const field of FIELDS) {
    const text = row[field.name] ?? ''
    if (field.type === 'flag') values[field.name] = YES.includes(text.toLowerCase())
    else values[field.name] = field.type === 'number' ? text.replace(',', '.') : text
  }
  return values
}

export function unknownColumns(rows) {
  const known = new Set(['patient', ...FIELDS.map((field) => field.name)])
  return Object.keys(rows[0] ?? {}).filter((name) => !known.has(name))
}

export function toCsv(rows) {
  const columns = Object.keys(rows[0])
  const cell = (value) => {
    // a text that starts with = + - @ would be run as a formula by Excel
    const text = typeof value === 'string' && /^[=+\-@]/.test(value) ? `'${value}` : String(value ?? '')
    return /[",;\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
  }
  return [columns, ...rows.map((row) => columns.map((name) => row[name]))].map((line) => line.map(cell).join(',')).join('\r\n')
}

export function download(name, text) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }))
  link.download = name
  link.click()
  URL.revokeObjectURL(link.href)
}
