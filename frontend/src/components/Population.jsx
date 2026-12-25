import { memo, useState } from 'react'
import { percent } from '../population.js'

const PER_ROW = 3 // cells side by side in one score interval
const CELL = 8
const TOP = 48
const x = (score, bins) => score * bins.length * PER_ROW * CELL

/** Every training patient as one cell. Deaths are at the bottom, so their heights can be compared. */
const Cells = memo(function Cells({ bins, base }) {
  return bins.map((bin) =>
    Array.from({ length: bin.patients }, (_, i) => (
      <circle key={`${bin.from}-${i}`} r="3.2" className={i < bin.died ? 'cell died' : 'cell survived'}
        cx={x(bin.from, bins) + ((i % PER_ROW) + 0.5) * CELL} cy={base - (Math.floor(i / PER_ROW) + 0.5) * CELL} />
    )),
  )
})

function Marker({ score, bins, base, label, pinned = false }) {
  const position = x(score, bins)
  const width = bins.length * PER_ROW * CELL
  const end = position > width - 130
  return (
    <g className={pinned ? 'marker pinned' : 'marker'} style={{ transform: `translateX(${position}px)` }}>
      <line y1={pinned ? 46 : 30} y2={base} />
      <circle cy={pinned ? 40 : 22} r={pinned ? 6 : 11} className="membrane" />
      {!pinned && <circle cx="2" cy="21" r="4.5" className="nucleus" />}
      <text x={end ? -18 : 18} y={pinned ? 44 : 27} textAnchor={end ? 'end' : 'start'}>{label}</text>
    </g>
  )
}

export default function Population({ bins, reference, score, pinnedScore }) {
  const [hovered, setHovered] = useState(null)
  const width = bins.length * PER_ROW * CELL
  const rows = Math.ceil(Math.max(...bins.map((bin) => bin.patients)) / PER_ROW)
  const base = TOP + rows * CELL
  const [low, high] = reference.cutpoints
  const groups = [
    { name: 'Low', from: 0, to: low, rate: reference.death_rates.low },
    { name: 'Medium', from: low, to: high, rate: reference.death_rates.medium },
    { name: 'High', from: high, to: 1, rate: reference.death_rates.high },
  ]
  const bin = hovered === null ? null : bins[hovered]
  return (
    <figure className="population">
      <div className="figure-head">
        <h3>{reference.training_patients.toLocaleString('en')} training patients, one cell each</h3>
        <p className="legend"><i className="died" />died of breast cancer<i className="survived" />did not</p>
      </div>
      <div className="scroll">
        <svg viewBox={`0 0 ${width} ${base + 62}`} role="img" onMouseLeave={() => setHovered(null)}
          aria-label="Training patients by score. The share of deaths grows with the score. The table below gives the numbers.">
          <Cells bins={bins} base={base} />
          <line x1="0" x2={width} y1={base} y2={base} className="axis" />
          {[0, 0.2, 0.4, 0.6, 0.8, 1].map((tick) => (
            <text key={tick} x={x(tick, bins)} y={base + 17} className="tick" textAnchor={tick === 0 ? 'start' : tick === 1 ? 'end' : 'middle'}>{tick}</text>
          ))}
          {groups.map((group) => (
            <g key={group.name} className="band">
              <line x1={x(group.from, bins) + 2} x2={x(group.to, bins) - 2} y1={base + 30} y2={base + 30} />
              <text x={(x(group.from, bins) + x(group.to, bins)) / 2} y={base + 50} textAnchor="middle">
                <tspan className="name">{group.name}</tspan>  {percent(group.rate)} died
              </text>
            </g>
          ))}
          {bins.map((item, i) => (
            <rect key={item.from} x={x(item.from, bins)} y={TOP} width={PER_ROW * CELL} height={base - TOP}
              className={hovered === i ? 'hit on' : 'hit'} onMouseEnter={() => setHovered(i)} />
          ))}
          {pinnedScore != null && <Marker score={pinnedScore} bins={bins} base={base} label="kept" pinned />}
          {score != null && <Marker score={score} bins={bins} base={base} label="this patient" />}
        </svg>
      </div>
      <figcaption>
        {bin
          ? <>Score {bin.from.toFixed(3)} to {bin.to.toFixed(3)}: <b>{bin.patients} patients</b>, {bin.died} died{bin.patients > 0 && ` (${percent(bin.rate)})`}.</>
          : 'Horizontal axis: score of the model. Move over the cells to read the counts.'}
      </figcaption>
      <details className="table-view">
        <summary>Show the numbers</summary>
        <table>
          <thead><tr><th>Score</th><th>Patients</th><th>Died of breast cancer</th></tr></thead>
          <tbody>
            {bins.filter((item) => item.patients > 0).map((item) => (
              <tr key={item.from}><td>{item.from.toFixed(3)} to {item.to.toFixed(3)}</td><td>{item.patients}</td><td>{item.died} ({percent(item.rate)})</td></tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  )
}
