// The patient form, field by field. Names, choices and limits are those of src/api/schemas.py.
// `column` is the METABRIC name used by the API in its explanations, when it differs from `name`.

const same = (...values) => values.map((value) => [value, value])
const STATUS = same('Positive', 'Negative')

export const FIELDS = [
  { name: 'age_at_diagnosis', label: 'Age at diagnosis', group: 'main', type: 'number', unit: 'years', min: 18, max: 110 },
  { name: 'tumor_size', label: 'Tumour size', group: 'main', type: 'number', unit: 'mm', min: 1, max: 200, slider: 100 },
  { name: 'lymph_nodes_examined_positive', label: 'Positive lymph nodes', group: 'main', type: 'number', unit: 'nodes', min: 0, max: 60, slider: 30, integer: true },
  { name: 'neoplasm_histologic_grade', label: 'Histologic grade', group: 'main', type: 'choice', numeric: true, options: same(1, 2, 3), hint: '3 = cells look the least like normal cells' },
  { name: 'pam50_subtype', column: 'pam50_+_claudin-low_subtype', label: 'PAM50 subtype', group: 'main', type: 'choice',
    options: [['LumA', 'Luminal A'], ['LumB', 'Luminal B'], ['Her2', 'HER2-enriched'], ['Basal', 'Basal-like'], ['claudin-low', 'Claudin-low'], ['Normal', 'Normal-like'], ['NC', 'Not classified']],
    hint: 'Comes from a gene-expression test' },

  { name: 'tumor_stage', label: 'Tumour stage', group: 'tumour', type: 'choice', numeric: true, options: same(0, 1, 2, 3, 4) },
  { name: 'cellularity', label: 'Cellularity', group: 'tumour', type: 'choice', options: same('Low', 'Moderate', 'High') },
  { name: 'tumor_other_histologic_subtype', label: 'Histologic type', group: 'tumour', type: 'select',
    options: [['Ductal/NST', 'Ductal (NST)'], ...same('Mixed', 'Lobular', 'Medullary', 'Mucinous'), ['Tubular/ cribriform', 'Tubular / cribriform'], ...same('Metaplastic', 'Other')] },
  { name: 'primary_tumor_laterality', label: 'Side', group: 'tumour', type: 'choice', options: same('Left', 'Right') },

  { name: 'er_status', label: 'Oestrogen receptor (ER)', group: 'molecular', type: 'choice', options: STATUS },
  { name: 'pr_status', label: 'Progesterone receptor (PR)', group: 'molecular', type: 'choice', options: STATUS },
  { name: 'her2_status', label: 'HER2', group: 'molecular', type: 'choice', options: STATUS },
  { name: 'her2_status_measured_by_snp6', label: 'HER2 copy number (SNP6)', group: 'molecular', type: 'select', options: [['NEUTRAL', 'Neutral'], ['GAIN', 'Gain'], ['LOSS', 'Loss'], ['UNDEF', 'Undefined']] },
  { name: 'integrative_cluster', label: 'Integrative cluster (IntClust)', group: 'molecular', type: 'select', options: same('1', '2', '3', '4ER+', '4ER-', '5', '6', '7', '8', '9', '10') },
  { name: 'three_gene_subtype', column: '3-gene_classifier_subtype', label: '3-gene classifier', group: 'molecular', type: 'select', options: same('ER+/HER2- Low Prolif', 'ER+/HER2- High Prolif', 'ER-/HER2-', 'HER2+') },
  { name: 'mutation_count', label: 'Number of mutations', group: 'molecular', type: 'number', unit: 'mutations', min: 0, max: 500, integer: true },

  { name: 'inferred_menopausal_state', label: 'Menopausal state', group: 'care', type: 'choice', options: [['Pre', 'Before'], ['Post', 'After']] },
  { name: 'type_of_breast_surgery', label: 'Surgery', group: 'care', type: 'choice', options: [['BREAST CONSERVING', 'Conserving'], ['MASTECTOMY', 'Mastectomy']] },
  { name: 'chemotherapy', label: 'Chemotherapy', group: 'care', type: 'flag' },
  { name: 'hormone_therapy', label: 'Hormone therapy', group: 'care', type: 'flag' },
  { name: 'radio_therapy', label: 'Radiotherapy', group: 'care', type: 'flag' },
]

export const OPTIONAL_GROUPS = [
  { id: 'molecular', title: 'Receptors and molecular tests' },
  { id: 'tumour', title: 'Tumour' },
  { id: 'care', title: 'Patient and treatment' },
]

// Columns that the API computes itself, or that a new patient cannot have
const OTHER_COLUMNS = {
  nottingham_prognostic_index: 'Nottingham index (NPI)',
  triple_negative: 'Triple-negative tumour',
  cohort: 'METABRIC cohort',
}

const byName = new Map(FIELDS.map((field) => [field.name, field]))
const byColumn = new Map(FIELDS.map((field) => [field.column ?? field.name, field]))

export const REQUIRED = FIELDS.filter((field) => field.group === 'main').map((field) => field.name)

export const EMPTY = Object.fromEntries(FIELDS.map((field) => [field.name, field.type === 'flag' ? false : '']))

// The two patients of the Swagger page
export const EXAMPLES = {
  low: { age_at_diagnosis: 58, tumor_size: 14, lymph_nodes_examined_positive: 0, neoplasm_histologic_grade: 1,
    pam50_subtype: 'LumA', integrative_cluster: '3', er_status: 'Positive', pr_status: 'Positive', her2_status: 'Negative' },
  high: { age_at_diagnosis: 61, tumor_size: 45, lymph_nodes_examined_positive: 6, neoplasm_histologic_grade: 3,
    pam50_subtype: 'LumB', integrative_cluster: '5', tumor_stage: 3, er_status: 'Positive', pr_status: 'Negative',
    her2_status: 'Positive', inferred_menopausal_state: 'Post', type_of_breast_surgery: 'MASTECTOMY',
    chemotherapy: true, hormone_therapy: true, radio_therapy: true },
}

export const isGiven = (field, value) => field.type === 'flag' || value !== ''

/** The sentence to show under a wrong value, or null. */
export function checkValue(field, value) {
  if (value === '') return REQUIRED.includes(field.name) ? 'Needed for the score' : null
  if (field.type !== 'number') return null
  const number = Number(value)
  if (Number.isNaN(number)) return 'Enter a number'
  if (field.integer && !Number.isInteger(number)) return 'Enter a whole number'
  if (number < field.min || number > field.max) return `Between ${field.min} and ${field.max}`
  return null
}

export function checkForm(values) {
  const errors = {}
  for (const field of FIELDS) {
    const error = checkValue(field, values[field.name])
    if (error) errors[field.name] = error
  }
  return errors
}

/** The JSON of the API: numbers as numbers, and no empty field. */
export function toPatient(values) {
  const patient = {}
  for (const field of FIELDS) {
    const value = values[field.name]
    if (!isGiven(field, value)) continue
    patient[field.name] = field.type === 'number' || field.numeric ? Number(value) : value
  }
  return patient
}

export function columnLabel(column) {
  return byColumn.get(column)?.label ?? OTHER_COLUMNS[column] ?? column
}

/** A value of the API explanation ("45.0", "MASTECTOMY", null) in words. */
export function columnValue(column, value) {
  if (value === null) return 'not given'
  const field = byColumn.get(column)
  if (field?.type === 'flag') return Number(value) === 1 ? 'yes' : 'no'
  if (column === 'triple_negative') return Number(value) === 1 ? 'yes' : 'no'
  if (field?.type === 'number') return `${Number(value)} ${field.unit}`
  if (field?.numeric) return String(Number(value))
  return field?.options.find(([option]) => option === value)?.[1] ?? value
}

export const getField = (name) => byName.get(name)
