# AI notes

AI tools were used during this project. Their contributions are described below.

## What the student decided

- Research question: Can we predict the type of skin disease from clinical features, and how much does a biopsy add?
- Dataset: The UCI Dermatology dataset, containing 366 records.
- Model A: 12 clinical and demographic features.
- Model B: all 34 predictors.
- Both models: multinomial logistic regression, L2 regularization, C = 1.
- Split: stratified 80/20, seed 42.
- Training scores: repeated stratified 5-fold cross-validation, 10 repeats.
- Baseline: always predict the most common class.

The student selected the research question and dataset and made the scientific decisions documented in this file.

The student supplied the verified scores in `app/model-results.json`. Those numbers were not recalculated for the website tables.

## AI tools used

### Cursor

Cursor, an AI coding assistant, was used to:

- Generate and implement the React website in `app/App.tsx`.
- Transform the original CSV dataset into `app/dermatology.json` without changing its values. Missing ages remained null. There are 8 missing ages.
- Implement the interactive probability explorer.
- Fit two logistic regression models offline using the 292 training rows only, with median imputation and standardization inside that fit.
- Save the fitted weights in `app/interactive-model.json`.
- Implement `app/predict.ts` to apply the fitted weights in the browser: fill missing values with the training median, standardize, and calculate probabilities using softmax.
- Perform code-related checks and help verify the application.

The training script is `tools/train_interactive_model.py`. It is not part of the uploaded website.

### ChatGPT

ChatGPT was used to:

- Explain probabilistic concepts and methods used in the project.
- Assist with reviewing the project methodology and documentation.
- Troubleshoot the production build configuration.
- Guide the process of building and deploying the website to Netlify.
- Help review the final submission requirements and AI-use documentation.

## Model and prediction verification

- The interactive models were fitted offline on the 292 training rows only.
- All 366 rows were checked against an independent copy of the same fit. The largest probability gap was about 4e-16.
- The clinical model ignored a biopsy feature.
- The combined model changed its predictions when that feature changed.
- Test-set predictions matched the stored confusion matrices and test scores, with gaps under 0.0000001.

## Project checks

- `node tools/check.mjs` passed after the interactive explorer was added.
- The production build was successfully generated using Vite.
- The application was deployed to Netlify.

