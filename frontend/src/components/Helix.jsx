import { FIELDS, isGiven } from '../fields.js'

const STEP = 26
const HEIGHT = 92
const MIDDLE = HEIGHT / 2
const RADIUS = 34
const TURN = 10.5 // base pairs in one turn of real DNA

const y = (x, side) => MIDDLE + side * RADIUS * Math.sin((2 * Math.PI * x) / (TURN * STEP))

function strand(side, width) {
  const points = []
  for (let x = 0; x <= width; x += 4) points.push(`${x},${y(x, side).toFixed(1)}`)
  return `M${points.join('L')}`
}

/** The patient record drawn as DNA: one base pair per field, lit when the field is filled. */
export default function Helix({ values }) {
  const width = STEP * (FIELDS.length + 1)
  const given = FIELDS.filter((field) => isGiven(field, values[field.name]))
  return (
    <figure className="helix">
      <svg viewBox={`-4 0 ${width + 8} ${HEIGHT}`} role="img" aria-label={`${given.length} of ${FIELDS.length} fields filled`}>
        {FIELDS.map((field, i) => {
          const x = STEP * (i + 1)
          const lit = given.includes(field)
          return (
            <g key={field.name} className={lit ? 'pair lit' : 'pair'}>
              <title>{`${field.label}: ${lit ? 'given' : 'not given'}`}</title>
              <line x1={x} x2={x} y1={y(x, 1)} y2={MIDDLE} className={i % 2 ? 'base-a' : 'base-b'} />
              <line x1={x} x2={x} y1={MIDDLE} y2={y(x, -1)} className={i % 2 ? 'base-b' : 'base-a'} />
            </g>
          )
        })}
        <path d={strand(1, width)} className="strand" />
        <path d={strand(-1, width)} className="strand" />
      </svg>
      <figcaption>
        <b>{given.length} of {FIELDS.length}</b> fields known. Each one is a base pair.
      </figcaption>
    </figure>
  )
}
