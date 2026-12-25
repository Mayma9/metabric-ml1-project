import { columnLabel } from '../fields.js'
import { percent, shareBelow } from '../population.js'
import Explanation from './Explanation.jsx'
import NpiScale from './NpiScale.jsx'
import Population from './Population.jsx'

const TITLES = { low: 'Low-risk group', medium: 'Medium-risk group', high: 'High-risk group' }

/** 100 cells: the easiest way to read a rate. */
function HundredCells({ rate }) {
  const died = Math.round(rate * 100)
  return (
    <svg viewBox="0 0 200 50" className="hundred" role="img" aria-label={`${died} of 100 patients of this group died of breast cancer`}>
      {Array.from({ length: 100 }, (_, i) => (
        <circle key={i} cx={(Math.floor(i / 5) + 0.5) * 10} cy={((i % 5) + 0.5) * 10} r="3.9" className={i < died ? 'cell died' : 'cell survived'} />
      ))}
    </svg>
  )
}

function Change({ now, before }) {
  const difference = now - before
  if (Math.abs(difference) < 0.0005) return <p className="change">Same score as the patient you kept.</p>
  return (
    <p className="change">
      <b className="mono">{difference > 0 ? '+' : '−'}{Math.abs(difference).toFixed(3)}</b> compared with the patient you kept ({before.toFixed(3)}).
      The model reacts to the values; this is not the effect of a treatment.
    </p>
  )
}

export default function Result({ state, bins, reference, pinned, onPin }) {
  const { prediction, error, loading, invalid } = state
  const score = prediction?.risk_score
  const missing = prediction?.missing_fields.filter((name) => name !== 'cohort') ?? []
  return (
    <div className="result" aria-busy={loading}>
      <div className="verdict" aria-live="polite">
        {error ? (
          <div className="message error"><h2>No score</h2><p>{error.message}</p></div>
        ) : invalid ? (
          <div className="message"><h2>Check the form</h2><p>One value is outside the accepted range. The score comes back when it is corrected.</p></div>
        ) : !prediction ? (
          <div className="message"><h2>Waiting for a patient</h2><p>Fill the five values on the form, or load an example. The score updates at each change.</p></div>
        ) : (
          <>
            <div>
              <h2 className={prediction.risk_group}>{TITLES[prediction.risk_group]}</h2>
              <p>
                In this group, <b>{Math.round(prediction.observed_death_rate * 100)} of 100</b> training patients died of breast cancer.
              </p>
              <p className="score">
                Score <b className="mono">{score.toFixed(3)}</b>, higher than {percent(shareBelow(score, bins))} of all training patients. It ranks patients; it is not a probability.
              </p>
              <button type="button" onClick={() => onPin(pinned === null ? score : null)}>
                {pinned === null ? 'Keep this score to compare' : 'Stop comparing'}
              </button>
              {pinned !== null && <Change now={score} before={pinned} />}
            </div>
            <HundredCells rate={prediction.observed_death_rate} />
          </>
        )}
      </div>
      <Population bins={bins} reference={reference} score={score} pinnedScore={pinned} />
      {prediction && (
        <div className="details">
          <Explanation items={prediction.explanation} />
          <div>
            <NpiScale npi={prediction.npi} />
            <section>
              <h3>What the model had to guess</h3>
              <p className="missing">{missing.length === 0 ? 'Nothing: every field is filled.' : missing.map(columnLabel).join(', ')}</p>
              {missing.length > 0 && <p className="note">Replaced by the usual value of the training patients.</p>}
            </section>
          </div>
        </div>
      )}
    </div>
  )
}
