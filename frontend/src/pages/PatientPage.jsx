import { useState } from 'react'
import Helix from '../components/Helix.jsx'
import PatientForm from '../components/PatientForm.jsx'
import Result from '../components/Result.jsx'
import { usePrediction } from '../usePrediction.js'

export default function PatientPage({ values, setValues, bins, reference }) {
  const [pinned, setPinned] = useState(null)
  const state = usePrediction(values)
  return (
    <>
      <div className="band-title">
        <h1>Where does this patient stand among {reference.training_patients.toLocaleString('en')} others?</h1>
        <Helix values={values} />
      </div>
      <div className="workspace">
        <PatientForm values={values} onReplace={setValues} serverErrors={state.error?.fields ?? {}}
          onChange={(name, value) => setValues((old) => ({ ...old, [name]: value }))} />
        <Result state={state} bins={bins} reference={reference} pinned={pinned} onPin={setPinned} />
      </div>
    </>
  )
}
