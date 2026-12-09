// Compare app/predict.ts with the probabilities saved by tools/train_interactive_model.py.
import {readFileSync} from 'node:fs';
import {predictProba} from '../app/predict.ts';

const root = new URL('..', import.meta.url);
const model = JSON.parse(readFileSync(new URL('../app/interactive-model.json', import.meta.url), 'utf8'));
const rows = JSON.parse(readFileSync(new URL('../app/dermatology.json', import.meta.url), 'utf8'));
const reference = JSON.parse(readFileSync(new URL('./prediction-reference.json', import.meta.url), 'utf8'));

function maxGap(left, right) {
  let gap = 0;
  for (let index = 0; index < left.length; index += 1) {
    gap = Math.max(gap, Math.abs(left[index] - right[index]));
  }
  return gap;
}

let worst = 0;
let worstCase = null;
let trainRows = 0;
let testRows = 0;
for (const item of reference.cases) {
  const values = rows[item.index];
  const clinical = predictProba(model.clinical, values);
  const combined = predictProba(model.combined, values);
  const gap = Math.max(maxGap(clinical, item.clinical), maxGap(combined, item.combined));
  if (gap > worst) {
    worst = gap;
    worstCase = item.index;
  }
  const clinicalSum = clinical.reduce((sum, value) => sum + value, 0);
  const combinedSum = combined.reduce((sum, value) => sum + value, 0);
  if (Math.abs(clinicalSum - 1) > 1e-10 || Math.abs(combinedSum - 1) > 1e-10) {
    throw new Error(`probabilities do not sum to 1 at row ${item.index}`);
  }
  if (item.split === 'train') trainRows += 1;
  if (item.split === 'test') testRows += 1;
}

const clinicalNames = new Set(model.clinical.features);
const histoNames = model.combined.features.filter(name => !clinicalNames.has(name));
if (model.clinical.features.length !== 12) throw new Error('clinical model should have 12 predictors');
if (model.combined.features.length !== 34) throw new Error('combined model should have 34 predictors');
if (histoNames.length !== 22) throw new Error('expected 22 histopathological predictors');
for (const name of histoNames) {
  if (clinicalNames.has(name)) throw new Error(`histopathological feature leaked into the clinical model: ${name}`);
}

const initial = reference.counterfactuals.initial;
const changed = reference.counterfactuals.erythemaChanged;
const histoChanged = reference.counterfactuals.histoChanged;
const initialGap = Math.max(
  maxGap(predictProba(model.clinical, initial.values), initial.clinical),
  maxGap(predictProba(model.combined, initial.values), initial.combined),
);
const changedGap = maxGap(predictProba(model.clinical, changed.values), changed.clinical);
const clinicalUntouched = maxGap(
  predictProba(model.clinical, changed.values),
  predictProba(model.clinical, histoChanged.values),
);
const combinedMoves = maxGap(
  predictProba(model.combined, changed.values),
  predictProba(model.combined, histoChanged.values),
);
const clinicalMoves = maxGap(
  predictProba(model.clinical, initial.values),
  predictProba(model.clinical, changed.values),
);

if (clinicalUntouched !== 0) throw new Error('clinical model changed when only a biopsy feature changed');
if (combinedMoves === 0) throw new Error('combined model did not change when a biopsy feature changed');
if (clinicalMoves === 0) throw new Error('clinical model did not change when erythema changed');
if (trainRows !== 292 || testRows !== 74) throw new Error(`unexpected split counts ${trainRows} ${testRows}`);
if (worst > 1e-8 || initialGap > 1e-8 || changedGap > 1e-8) {
  throw new Error(`prediction gap ${worst} at row ${worstCase}`);
}

console.log(JSON.stringify({
  rows: reference.cases.length,
  trainRows,
  testRows,
  maxAbsoluteGap: worst,
  worstCase,
  initialGap,
  erythemaChangedGap: changedGap,
  clinicalIgnoresBiopsy: clinicalUntouched === 0,
  combinedRespondsToBiopsy: combinedMoves > 0,
  clinicalRespondsToErythema: clinicalMoves > 0,
  passed: true,
}, null, 2));
