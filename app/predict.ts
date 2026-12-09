// Predict disease probabilities from the exported multinomial logistic model.
// The inputs are raw feature values. Missing values use the training median.
// Each feature is then standardized with the training mean and scale.
// Softmax turns the six class scores into probabilities.

export type FittedModel = {
  features: string[];
  medians: number[];
  means: number[];
  scales: number[];
  intercepts: number[];
  coefficients: number[][];
  classes: number[];
};

export function softmax(logits: number[]): number[] {
  let maxLogit = logits[0];
  for (let index = 1; index < logits.length; index += 1) {
    if (logits[index] > maxLogit) maxLogit = logits[index];
  }
  const exps = logits.map(logit => Math.exp(logit - maxLogit));
  let sum = 0;
  for (const value of exps) sum += value;
  return exps.map(value => value / sum);
}

export function predictProba(model: FittedModel, values: Record<string, number | null>): number[] {
  const scaled = model.features.map((name, index) => {
    const raw = values[name];
    const filled = raw === null || raw === undefined || Number.isNaN(raw) ? model.medians[index] : raw;
    return (filled - model.means[index]) / model.scales[index];
  });
  const logits = model.intercepts.map((intercept, classIndex) => {
    let score = intercept;
    const weights = model.coefficients[classIndex];
    for (let index = 0; index < scaled.length; index += 1) {
      score += weights[index] * scaled[index];
    }
    return score;
  });
  return softmax(logits);
}
