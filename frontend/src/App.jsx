import { useEffect, useMemo, useState } from 'react'
import { getHealth } from './api.js'
import reference from './data/reference.json'
import { EMPTY } from './fields.js'
import BatchPage from './pages/BatchPage.jsx'
import ModelPage from './pages/ModelPage.jsx'
import PatientPage from './pages/PatientPage.jsx'
import { toBins } from './population.js'

const PAGES = [['patient', 'One patient'], ['list', 'Several patients'], ['model', 'The model']]
const currentPage = () => PAGES.find(([id]) => id === window.location.hash.slice(1))?.[0] ?? 'patient'

function useHealth() {
  const [health, setHealth] = useState({ text: 'Connecting to the API', state: 'wait' })
  useEffect(() => {
    const check = () => getHealth()
      .then((answer) => setHealth(answer.model_loaded ? { text: 'Model ready', state: 'ok' } : { text: 'Model not loaded', state: 'off' }))
      .catch(() => setHealth({ text: 'API not reachable', state: 'off' }))
    check()
    const timer = setInterval(check, 10_000)
    return () => clearInterval(timer)
  }, [])
  return health
}

export default function App() {
  const [page, setPage] = useState(currentPage)
  const [values, setValues] = useState(EMPTY) // kept here, so the form survives a change of page
  const bins = useMemo(() => toBins(reference.histogram), [])
  const health = useHealth()

  useEffect(() => {
    const follow = () => { setPage(currentPage()); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', follow)
    return () => window.removeEventListener('hashchange', follow)
  }, [])

  function open(patient) {
    setValues(patient)
    window.location.hash = 'patient'
  }

  return (
    <>
      <header>
        <a href="#patient" className="brand"><img src="/cell.svg" alt="" width="26" height="26" />PrognoGen</a>
        <nav aria-label="Pages">
          {PAGES.map(([id, title]) => <a key={id} href={`#${id}`} aria-current={page === id ? 'page' : undefined}>{title}</a>)}
        </nav>
        <p className={`health ${health.state}`} role="status">{health.text}</p>
      </header>
      <main>
        {page === 'patient' && <PatientPage values={values} setValues={setValues} bins={bins} reference={reference} />}
        {page === 'list' && <BatchPage onOpen={open} />}
        {page === 'model' && <ModelPage reference={reference} />}
      </main>
      <footer>
        <p><b>Student project, not a medical device.</b> Do not use it for a real medical decision.</p>
        <p>Data: METABRIC (Curtis et al. 2012, Pereira et al. 2016), via cBioPortal. Machine Learning 1, TEK-UP University.</p>
      </footer>
    </>
  )
}
