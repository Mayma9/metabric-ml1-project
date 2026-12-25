import { EMPTY, EXAMPLES, FIELDS, OPTIONAL_GROUPS, checkValue, isGiven } from '../fields.js'

function NumberField({ field, value, onChange, describedBy, invalid }) {
  return (
    <div className="number">
      {field.slider || field.name === 'age_at_diagnosis' ? (
        <input type="range" aria-label={`${field.label}, slider`} min={field.min} max={field.slider ?? field.max}
          value={value === '' ? field.min : value} onChange={(event) => onChange(event.target.value)} />
      ) : null}
      <input id={field.name} type="number" inputMode="decimal" min={field.min} max={field.max} step={field.integer ? 1 : 'any'}
        value={value} aria-describedby={describedBy} aria-invalid={invalid} onChange={(event) => onChange(event.target.value)} />
      <span className="unit">{field.unit}</span>
    </div>
  )
}

function ChoiceField({ field, value, onChange }) {
  return (
    <div className="choices">
      {field.options.map(([option, text]) => (
        <label key={option}>
          <input type="radio" name={field.name} checked={String(value) === String(option)} onChange={() => onChange(option)}
            onClick={() => String(value) === String(option) && field.group !== 'main' && onChange('')} />
          <span>{text}</span>
        </label>
      ))}
    </div>
  )
}

function Field({ field, value, onChange, serverError, showMissing }) {
  const problem = checkValue(field, value)
  const error = serverError ?? (value !== '' || showMissing ? problem : null)
  const noteId = `${field.name}-note`
  const change = (next) => onChange(field.name, next)

  if (field.type === 'flag') {
    return (
      <label className="flag">
        <input type="checkbox" checked={value} onChange={(event) => change(event.target.checked)} />
        {field.label}
      </label>
    )
  }
  const note = (error || field.hint) && <p id={noteId} className={error ? 'note error' : 'note'}>{error ?? field.hint}</p>
  if (field.type === 'choice') {
    return (
      <fieldset className="field">
        <legend>{field.label}</legend>
        <ChoiceField field={field} value={value} onChange={change} />
        {note}
      </fieldset>
    )
  }
  return (
    <div className="field">
      <label htmlFor={field.name}>{field.label}</label>
      {field.type === 'number' ? (
        <NumberField field={field} value={value} onChange={change} describedBy={note ? noteId : undefined} invalid={Boolean(error)} />
      ) : (
        <select id={field.name} value={value} onChange={(event) => change(event.target.value)}>
          <option value="">Not known</option>
          {field.options.map(([option, text]) => <option key={option} value={option}>{text}</option>)}
        </select>
      )}
      {note}
    </div>
  )
}

export default function PatientForm({ values, onChange, onReplace, serverErrors }) {
  const started = FIELDS.some((field) => field.type !== 'flag' && isGiven(field, values[field.name]))
  const show = (group) => FIELDS.filter((field) => field.group === group).map((field) => (
    <Field key={field.name} field={field} value={values[field.name]} onChange={onChange}
      serverError={serverErrors[field.name]} showMissing={started} />
  ))
  return (
    <form className="form" onSubmit={(event) => event.preventDefault()} aria-label="Patient data">
      <div className="examples">
        <span>Load an example</span>
        <button type="button" onClick={() => onReplace({ ...EMPTY, ...EXAMPLES.low })}>Small tumour</button>
        <button type="button" onClick={() => onReplace({ ...EMPTY, ...EXAMPLES.high })}>Large tumour</button>
        <button type="button" className="quiet" onClick={() => onReplace(EMPTY)}>Clear</button>
      </div>
      <h2>Five values are needed</h2>
      {show('main')}
      <h2>The rest is optional</h2>
      <p className="note">An empty field is replaced by the usual value of the training patients. Click a chosen answer again to empty it.</p>
      {OPTIONAL_GROUPS.map((group) => {
        const fields = FIELDS.filter((field) => field.group === group.id && field.type !== 'flag')
        const filled = fields.filter((field) => isGiven(field, values[field.name])).length
        return (
          <details key={group.id}>
            <summary>{group.title}<span>{filled} of {fields.length}</span></summary>
            {show(group.id)}
          </details>
        )
      })}
    </form>
  )
}
