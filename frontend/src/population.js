// Position of a score among the training patients, from the counts of src/data/reference.json.

/** One entry per score interval, with the share of the patients who died. */
export function toBins({ survived, died }) {
  return survived.map((alive, i) => {
    const patients = alive + died[i]
    return { from: i / survived.length, to: (i + 1) / survived.length, survived: alive, died: died[i], patients, rate: patients ? died[i] / patients : null }
  })
}

/** Share of the training patients with a lower score (inside an interval, patients are spread evenly). */
export function shareBelow(score, bins) {
  let below = 0
  let total = 0
  for (const bin of bins) {
    total += bin.patients
    if (score >= bin.to) below += bin.patients
    else if (score > bin.from) below += (bin.patients * (score - bin.from)) / (bin.to - bin.from)
  }
  return below / total
}

export const percent = (share) => `${Math.round(share * 100)}%`
