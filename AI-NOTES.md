# AI notes

The student chose the question, the dataset, and the model plan. Cursor (an AI coding assistant) wrote the website code and the notes below.

## What the student decided

- Question: Can we predict the type of skin disease from clinical features, and how much does a biopsy add?
- Data: the UCI Dermatology file the student already had (366 records).
- Model A: 12 clinical and demographic features. Model B: all 34 predictors.
- Both models: multinomial logistic regression, L2 regularization, C = 1.
- Split: stratified 80/20, seed 42. Training scores use repeated stratified 5-fold cross-validation, 10 repeats.
- Baseline: always predict the most common class.
- The student supplied the verified scores in `app/model-results.json`. Those numbers were not recalculated for the tables.

## What the AI did

- Converted the student’s CSV into `app/dermatology.json` without changing values. Missing ages stayed null. There are 8 missing ages.
- Built the research page in `app/App.tsx` from those files.
- For the explorer, fit two logistic models offline on the 292 training rows only, with median imputation and standardization inside that fit. Saved the weights in `app/interactive-model.json`. The training script is `tools/train_interactive_model.py`. It is not part of the uploaded site.
- `app/predict.ts` applies those weights in the browser: fill a missing value with the training median, standardize, then softmax.
- Checked all 366 rows against an independent copy of the same fit. The largest probability gap was about 4e-16. The clinical model ignored a biopsy feature. The combined model moved when that feature changed. The test-set predictions matched the stored confusion matrices and the stored test scores (gaps under 0.0000001).
- `node tools/check.mjs` passed after the explorer was added.
- The starter coin-flip file `app/flips.json` was removed because the site no longer uses it.
