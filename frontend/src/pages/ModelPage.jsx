import { percent } from '../population.js'

const signed = (number) => `${number < 0 ? '−' : '+'}${Math.abs(number).toFixed(3)}`

const FROM = 0.5
const TO = 0.8

function AucRow({ label, note, value, strong }) {
  const position = `${((value - FROM) / (TO - FROM)) * 100}%`
  return (
    <li className={strong ? 'strong' : undefined}>
      <span>{label}<small>{note}</small></span>
      <span className="line"><i style={{ width: position }} /><b style={{ left: position }} /></span>
      <span className="mono">{value.toFixed(3)}</span>
    </li>
  )
}

/** A block of cells, one per patient; the first `flagged` ones are above the threshold. */
function CellBlock({ total, flagged, className, title, text }) {
  const columns = 16
  const rows = Math.ceil(total / columns)
  return (
    <figure className="cell-block">
      <svg viewBox={`0 0 ${columns * 10} ${rows * 10}`} role="img" aria-label={`${title}: ${flagged} of ${total} flagged`}>
        {Array.from({ length: total }, (_, i) => (
          <circle key={i} cx={((i % columns) + 0.5) * 10} cy={(Math.floor(i / columns) + 0.5) * 10} r="3.6"
            className={i < flagged ? `cell ${className}` : `cell ${className} hollow`} />
        ))}
      </svg>
      <figcaption><b>{title}</b>{text}</figcaption>
    </figure>
  )
}

export default function ModelPage({ reference }) {
  const { test, training_patients: training } = reference
  const same = test.official_npi
  const [gainLow, gainHigh] = same.gain_interval
  const others = test.patients - test.deaths
  return (
    <>
      <div className="band-title"><h1>How far can you trust the score?</h1></div>
      <div className="sheet">
        <p className="lead">
          The model is a logistic regression on 24 clinical columns. It learned from {training.toLocaleString('en')} METABRIC patients and was tested once, on {test.patients} others.
        </p>

        <div className="findings">
          <section>
            <h2>For a new patient, it is close to the NPI</h2>
            <ul className="auc">
              <AucRow label="Nottingham index" note="size, nodes, grade" value={same.auc_npi} />
              <AucRow label="This interface" note="new patient, cohort unknown" value={same.auc_new_patient} strong />
              <AucRow label="Same model" note="patient of a METABRIC cohort" value={same.auc_known_cohort} />
            </ul>
            <p>
              Gain over the index for a new patient: {signed(same.auc_new_patient - same.auc_npi)}, 95% interval {signed(gainLow)} to {signed(gainHigh)}.
              {gainLow < 0 && ' The interval contains zero, so this gain is not proven.'}
            </p>
            <p className="note">
              ROC-AUC on the {same.patients} test patients whose NPI can be computed; the axis starts at 0.5, a random ranking.
              The cohort tells where and when a patient was treated and followed; a new patient has none.
            </p>
          </section>

          <section>
            <h2>It finds most deaths, at the price of false alarms</h2>
            <div className="blocks">
              <CellBlock total={test.deaths} flagged={test.deaths_found} className="died" title={`${test.deaths_found} of ${test.deaths} deaths found`}
                text={`Hollow cells: the ${test.deaths - test.deaths_found} deaths it missed.`} />
              <CellBlock total={others} flagged={test.false_alarms} className="survived" title={`${test.false_alarms} false alarms among ${others} others`}
                text="Hollow cells: correctly left out." />
            </div>
            <p className="note">Test patients, threshold {reference.threshold.toFixed(3)}, cohort hidden. The threshold was chosen on the training patients to find 80% of the deaths; on the test set it finds {percent(test.deaths_found / test.deaths)}.</p>
          </section>

          <section>
            <h2>489 genes did not improve it</h2>
            <p>
              Adding the expression of 489 genes and the mutations changed the test ROC-AUC by −0.001 (95% interval −0.030 to +0.030).
              The clinical columns already contain a summary of the genes: the PAM50 subtype and the integrative cluster both come from a molecular test.
            </p>
          </section>

          <section>
            <h2>What it does not know</h2>
            <ul className="limits">
              <li><b>Time.</b> Living patients were followed for different durations. The model ignores this.</li>
              <li><b>Other causes of death.</b> They count here as “did not die of breast cancer”.</li>
              <li><b>Causes.</b> It learned associations. Changing a value on the form does not simulate a treatment.</li>
              <li><b>Other populations.</b> No patient from another study was tested.</li>
            </ul>
          </section>
        </div>
      </div>
    </>
  )
}
