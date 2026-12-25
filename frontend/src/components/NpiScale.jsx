const MIN = 2
const MAX = 8
const LIMITS = [3.4, 5.4] // usual limits of the three NPI groups
const place = (npi) => `${((Math.min(Math.max(npi, MIN), MAX) - MIN) / (MAX - MIN)) * 100}%`

export function npiGroup(npi) {
  if (npi <= LIMITS[0]) return 'good'
  return npi <= LIMITS[1] ? 'moderate' : 'poor'
}

/** The index that doctors already use, computed from size, nodes and grade. */
export default function NpiScale({ npi }) {
  return (
    <section className="npi">
      <h3>What the usual index says</h3>
      <p><b className="mono">{npi.toFixed(2)}</b> Nottingham Prognostic Index: <b>{npiGroup(npi)} prognosis</b></p>
      <div className="scale" aria-hidden="true">
        {LIMITS.map((limit) => <i key={limit} style={{ left: place(limit) }}><span>{limit}</span></i>)}
        <b style={{ left: place(npi) }} />
      </div>
      <p className="note">Size, nodes and grade only.</p>
    </section>
  )
}
