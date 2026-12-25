import { columnLabel, columnValue } from '../fields.js'

/** Bars around a central axis: to the right the value raises the score, to the left it lowers it. */
export default function Explanation({ items }) {
  const largest = Math.max(...items.map((item) => Math.abs(item.contribution)))
  const treated = items.some((item) => ['chemotherapy', 'hormone_therapy', 'radio_therapy'].includes(item.feature))
  return (
    <section className="explanation">
      <h3>What moved this score the most</h3>
      <div className="directions" aria-hidden="true"><span>lowers</span><span>raises</span></div>
      <ul>
        {items.map((item) => (
          <li key={item.feature}>
            <span className="what">{columnLabel(item.feature)}<small>{columnValue(item.feature, item.value)}</small></span>
            <span className="track">
              <span className={item.contribution > 0 ? 'bar raises' : 'bar lowers'} style={{ width: `${(Math.abs(item.contribution) / largest) * 50}%` }} />
            </span>
            <span className="amount" aria-label={item.effect}>{item.contribution > 0 ? '+' : '−'}{Math.abs(item.contribution).toFixed(2)}</span>
          </li>
        ))}
      </ul>
      <p className="note">
        Effect on the log-odds of the score.{' '}
        {treated && 'A treatment can raise the score because it was given to patients with a more serious cancer. It does not mean that the treatment is harmful.'}
      </p>
    </section>
  )
}
