import {useMemo, useState} from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import styled from 'styled-components';
import records from './dermatology.json';
import fitted from './interactive-model.json';
import results from './model-results.json';
import {predictProba, type FittedModel} from './predict';

type Patient = {
  age: number | null;
  class: number;
  [key: string]: number | null;
};

type MeanSd = {mean: number; sd: number};

type ModelId = 'baseline' | 'clinical' | 'combined';

const patients = records as Patient[];

type FeatureControlSpec = {
  name: string;
  group: 'clinical' | 'histopathological';
  values: number[];
  initial: number;
};

const interactiveModel = fitted as {
  controls: FeatureControlSpec[];
  clinical: FittedModel;
  combined: FittedModel;
};

function startingInputs(): Record<string, number> {
  return Object.fromEntries(interactiveModel.controls.map(control => [control.name, control.initial]));
}

const MODEL_IDS: ModelId[] = ['baseline', 'clinical', 'combined'];

const COLORS: Record<ModelId, string> = {
  baseline: '#5c6b7a',
  clinical: '#1f4e79',
  combined: '#0f6f6a',
};

const SHORT: Record<number, string> = {
  1: 'Psoriasis',
  2: 'Seb. derm.',
  3: 'Lichen planus',
  4: 'P. rosea',
  5: 'Chronic derm.',
  6: 'PRP',
};

const DISEASE_NOTES: Record<number, string> = {
  1: 'A chronic inflammatory disease. Plaques are often well defined and covered with scale.',
  2: 'Redness and greasy scale, often on the scalp, face, and chest.',
  3: 'Itchy, flat-topped bumps. The mouth and the wrists are often involved.',
  4: 'An acute rash. It often starts with one larger patch, then smaller oval patches on the trunk.',
  5: 'Long-lasting itchy inflammation of the skin, in the eczema family.',
  6: 'A rare disease. The skin can turn reddish-orange, with scale and small follicular plugs.',
};

const FEATURE_LABELS: Record<string, string> = {
  erythema: 'Erythema',
  scaling: 'Scaling',
  definite_borders: 'Definite borders',
  itching: 'Itching',
  koebner_phenomenon: 'Koebner phenomenon',
  polygonal_papules: 'Polygonal papules',
  follicular_papules: 'Follicular papules',
  oral_mucosal_involvement: 'Oral mucosal involvement',
  knee_and_elbow_involvement: 'Knee and elbow involvement',
  scalp_involvement: 'Scalp involvement',
  family_history: 'Family history',
  age: 'Age',
  melanin_incontinence: 'Melanin incontinence',
  eosinophils_in_the_infiltrate: 'Eosinophils in the infiltrate',
  pnl_infiltrate: 'PNL infiltrate',
  fibrosis_of_the_papillary_dermis: 'Fibrosis of the papillary dermis',
  exocytosis: 'Exocytosis',
  acanthosis: 'Acanthosis',
  hyperkeratosis: 'Hyperkeratosis',
  parakeratosis: 'Parakeratosis',
  clubbing_of_the_rete_ridges: 'Clubbing of the rete ridges',
  elongation_of_the_rete_ridges: 'Elongation of the rete ridges',
  thinning_of_the_suprapapillary_epidermis: 'Thinning of the suprapapillary epidermis',
  spongiform_pustule: 'Spongiform pustule',
  munro_microabcess: 'Munro microabscess',
  focal_hypergranulosis: 'Focal hypergranulosis',
  disappearance_of_the_granular_layer: 'Disappearance of the granular layer',
  vacuolisation_and_damage_of_basal_layer: 'Vacuolisation and damage of the basal layer',
  spongiosis: 'Spongiosis',
  'saw-tooth_appearance_of_retes': 'Saw-tooth appearance of rete ridges',
  follicular_horn_plug: 'Follicular horn plug',
  perifollicular_parakeratosis: 'Perifollicular parakeratosis',
  inflammatory_monoluclear_inflitrate: 'Inflammatory mononuclear infiltrate',
  'band-like_infiltrate': 'Band-like infiltrate',
};

const METRICS: {key: 'accuracy' | 'macroF1' | 'balancedAccuracy' | 'averageLog10Likelihood'; label: string; chart: string}[] = [
  {key: 'accuracy', label: 'Accuracy', chart: 'Accuracy'},
  {key: 'macroF1', label: 'Macro-F1', chart: 'Macro-F1'},
  {key: 'balancedAccuracy', label: 'Balanced accuracy', chart: 'Balanced accuracy'},
  {key: 'averageLog10Likelihood', label: 'Average log₁₀ likelihood', chart: 'Log₁₀ likelihood'},
];

function formatStat(value: number): string {
  const text = value.toFixed(7).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');
  return text === '-0' ? '0' : text;
}

function formatMeanSd(value: MeanSd): string {
  return `${formatStat(value.mean)} ± ${formatStat(value.sd)}`;
}

function featureName(key: string): string {
  return FEATURE_LABELS[key] ?? key;
}

function rowSum(row: number[]): number {
  return row.reduce((sum, value) => sum + value, 0);
}

const Page = styled.div`
  min-height: 100vh;
  background: #f6f5f2;
  color: #142033;
  font-family: 'Iowan Old Style', Palatino, Georgia, serif;
  font-size: 18px;
  line-height: 1.55;
`;

const Frame = styled.div`
  max-width: 1080px;
  margin: 0 auto;
  padding: 28px 20px 64px;
`;

const Skip = styled.a`
  position: absolute;
  left: 16px;
  top: -48px;
  background: #1f4e79;
  color: #ffffff;
  padding: 10px 14px;
  z-index: 2;
  &:focus {
    top: 16px;
  }
`;

const Hero = styled.header`
  background: #ffffff;
  border: 1px solid #d5dde6;
  border-top: 6px solid #1f4e79;
  padding: 32px 28px 28px;
`;

const Eyebrow = styled.p`
  margin: 0 0 10px;
  color: #1f4e79;
  font-family: system-ui, sans-serif;
  font-size: 16px;
  letter-spacing: 0.04em;
  text-transform: uppercase;
`;

const Title = styled.h1`
  margin: 0;
  font-size: 40px;
  line-height: 1.15;
  font-weight: 650;
  @media (max-width: 700px) {
    font-size: 32px;
  }
`;

const Subtitle = styled.p`
  margin: 14px 0 0;
  font-size: 22px;
  color: #243446;
`;

const Notice = styled.p`
  margin: 22px 0 0;
  padding: 12px 14px;
  background: #f8f1e7;
  color: #3d2914;
  border-left: 4px solid #8a5a2b;
  font-family: system-ui, sans-serif;
  font-size: 16px;
`;

const Nav = styled.nav`
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  margin: 18px 0 8px;
  font-family: system-ui, sans-serif;
  font-size: 16px;
  a {
    color: #1a3f66;
    text-underline-offset: 3px;
  }
  a:focus-visible {
    outline: 3px solid #1f4e79;
    outline-offset: 3px;
  }
`;

const Section = styled.section`
  margin-top: 28px;
  background: #ffffff;
  border: 1px solid #d5dde6;
  padding: 28px;
`;

const Heading = styled.h2`
  margin: 0 0 8px;
  font-size: 30px;
  line-height: 1.2;
`;

const Kicker = styled.p`
  margin: 0 0 18px;
  color: #1f4e79;
  font-family: system-ui, sans-serif;
  font-size: 16px;
`;

const Prose = styled.div`
  font-family: system-ui, sans-serif;
  font-size: 18px;
  p {
    margin: 0 0 14px;
  }
`;

const Question = styled.blockquote`
  margin: 0 0 18px;
  padding: 4px 0 4px 16px;
  border-left: 4px solid #1f4e79;
  font-size: 22px;
  line-height: 1.4;
`;

const Grid = styled.div`
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  margin: 8px 0 18px;
  @media (max-width: 800px) {
    grid-template-columns: 1fr;
  }
`;

const Card = styled.article`
  border: 1px solid #d5dde6;
  background: #fbfaf8;
  padding: 16px 16px 8px;
  h3 {
    margin: 0 0 8px;
    font-size: 20px;
  }
  p {
    margin: 0 0 10px;
    font-family: system-ui, sans-serif;
    font-size: 16px;
  }
`;

const Meta = styled.ul`
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 0 0 18px;
  padding: 0;
  list-style: none;
  font-family: system-ui, sans-serif;
  li {
    background: #eef3f8;
    color: #142033;
    padding: 8px 12px;
    font-size: 16px;
  }
`;

const Split = styled.div`
  display: grid;
  grid-template-columns: 1.2fr 0.8fr;
  gap: 18px;
  align-items: start;
  @media (max-width: 800px) {
    grid-template-columns: 1fr;
  }
`;

const ChartBox = styled.div`
  width: 100%;
  height: 380px;
  min-width: 0;
`;

const TableWrap = styled.div`
  overflow-x: auto;
  &:focus-visible {
    outline: 3px solid #1f4e79;
    outline-offset: 3px;
  }
`;

const Table = styled.table`
  width: 100%;
  border-collapse: collapse;
  font-family: system-ui, sans-serif;
  font-size: 16px;
  font-variant-numeric: tabular-nums;
  caption {
    text-align: left;
    font-weight: 650;
    margin-bottom: 8px;
    font-size: 16px;
  }
  th,
  td {
    border-bottom: 1px solid #d5dde6;
    padding: 10px 8px;
    text-align: left;
    vertical-align: top;
  }
  th {
    color: #142033;
    font-weight: 650;
  }
`;

const MatrixTable = styled(Table)`
  min-width: 760px;
  th,
  td {
    text-align: center;
  }
  th:first-child,
  td:first-child {
    text-align: left;
  }
`;

const Field = styled.fieldset`
  border: 1px solid #d5dde6;
  margin: 0 0 16px;
  padding: 12px 14px 14px;
  legend {
    padding: 0 6px;
    font-family: system-ui, sans-serif;
    font-size: 16px;
    font-weight: 650;
  }
`;

const ChoiceRow = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
`;

const Choice = styled.button<{ $on: boolean }>`
  font: inherit;
  font-family: system-ui, sans-serif;
  font-size: 16px;
  padding: 10px 14px;
  border: 2px solid ${p => (p.$on ? '#1f4e79' : '#8aa0b5')};
  background: ${p => (p.$on ? '#1f4e79' : '#ffffff')};
  color: ${p => (p.$on ? '#ffffff' : '#142033')};
  cursor: pointer;
  &:focus-visible {
    outline: 3px solid #0f6f6a;
    outline-offset: 3px;
  }
`;

const FeatureList = styled.ol`
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px 16px;
  margin: 0;
  padding: 0 0 0 22px;
  font-family: system-ui, sans-serif;
  font-size: 16px;
  li {
    padding: 8px 10px;
    background: #fbfaf8;
    border: 1px solid #e4ebf2;
  }
  span {
    display: block;
    color: #243446;
  }
  @media (max-width: 700px) {
    grid-template-columns: 1fr;
  }
`;

const Formula = styled.p`
  margin: 0 0 14px;
  padding: 14px 16px;
  background: #f4f7fb;
  border: 1px solid #d5dde6;
  font-family: 'Iowan Old Style', Palatino, Georgia, serif;
  font-size: 20px;
  line-height: 1.45;
`;

const Three = styled.div`
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 8px 0 16px;
  @media (max-width: 800px) {
    grid-template-columns: 1fr;
  }
`;

const Swatch = styled.span<{ $color: string }>`
  display: inline-block;
  width: 12px;
  height: 12px;
  margin-right: 8px;
  background: ${p => p.$color};
  vertical-align: baseline;
`;

const ExplorerLayout = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(280px, 0.85fr);
  gap: 18px;
  align-items: start;
  @media (max-width: 800px) {
    grid-template-columns: 1fr;
  }
`;

const ControlGrid = styled.div`
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px 16px;
  margin: 8px 0 16px;
  @media (max-width: 700px) {
    grid-template-columns: 1fr;
  }
`;

const ControlBlock = styled.div`
  font-family: system-ui, sans-serif;
  font-size: 16px;
  label {
    display: block;
    margin-bottom: 4px;
  }
  input[type='range'] {
    width: 100%;
    accent-color: #1f4e79;
  }
`;

const StickyPanel = styled.div`
  position: sticky;
  top: 12px;
  display: grid;
  gap: 12px;
  @media (max-width: 800px) {
    position: static;
  }
`;

const ProbCard = styled.article`
  border: 1px solid #d5dde6;
  background: #fbfaf8;
  padding: 14px;
  h3 {
    margin: 0 0 8px;
    font-size: 20px;
  }
  p {
    margin: 0 0 8px;
    font-family: system-ui, sans-serif;
    font-size: 16px;
  }
`;

const ProbRow = styled.div`
  display: grid;
  grid-template-columns: minmax(120px, 1.1fr) minmax(70px, 1.4fr) 64px;
  gap: 8px;
  align-items: center;
  margin: 6px 0;
  font-family: system-ui, sans-serif;
  font-size: 16px;
`;

const Track = styled.div`
  height: 16px;
  background: #d5dde6;
`;

const Fill = styled.div<{ $on: boolean }>`
  height: 100%;
  background: ${p => (p.$on ? '#1f4e79' : '#5d84ab')};
`;

const Disclaimer = styled.p`
  margin: 0 0 16px;
  padding: 14px 16px;
  background: #3d2914;
  color: #ffffff;
  font-family: system-ui, sans-serif;
  font-size: 18px;
  font-weight: 650;
`;

const Foot = styled.footer`
  margin-top: 22px;
  font-family: system-ui, sans-serif;
  font-size: 16px;
  color: #142033;
  a {
    color: #1a3f66;
  }
`;

function cellTone(value: number, max: number): {background: string; color: string} {
  if (value === 0 || max === 0) return {background: '#f4f6f8', color: '#142033'};
  const share = value / max;
  if (share > 0.55) return {background: '#163a5f', color: '#ffffff'};
  if (share > 0.25) return {background: '#1f4e79', color: '#ffffff'};
  return {background: '#d6e2f0', color: '#142033'};
}

function ClassChart({rows}: {rows: {short: string; count: number; name: string}[]}) {
  const summary = rows.map(row => `${row.name}: ${row.count}`).join('; ');
  return (
    <ChartBox role="img" aria-label={`Bar chart of patients in each disease class. ${summary}.`}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{top: 8, right: 16, bottom: 8, left: 8}}>
          <CartesianGrid stroke="#e2e8ef" horizontal={false} />
          <XAxis type="number" tick={{fontSize: 16, fill: '#142033'}} allowDecimals={false} />
          <YAxis type="category" dataKey="short" width={148} tick={{fontSize: 16, fill: '#142033'}} />
          <Tooltip contentStyle={{fontSize: 16, color: '#142033'}} />
          <Bar dataKey="count" name="Patients" fill="#1f4e79" />
        </BarChart>
      </ResponsiveContainer>
    </ChartBox>
  );
}

function MetricChart({
  title,
  data,
  label,
  series,
  note,
}: {
  title: string;
  data: {metric: string; baseline?: number; clinical?: number; combined?: number}[];
  label: string;
  series: ModelId[];
  note?: string;
}) {
  const names: Record<ModelId, string> = {baseline: 'Baseline', clinical: 'Clinical', combined: 'Combined'};
  return (
    <div>
      <h3 style={{fontSize: 20, margin: '18px 0 8px'}}>{title}</h3>
      {note ? <p style={{fontFamily: 'system-ui, sans-serif', fontSize: 16, margin: '0 0 8px'}}>{note}</p> : null}
      <ChartBox role="img" aria-label={label}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{top: 8, right: 8, bottom: 8, left: 16}}>
            <CartesianGrid stroke="#e2e8ef" />
            <XAxis dataKey="metric" tick={{fontSize: 16, fill: '#142033'}} interval={0} />
            <YAxis tick={{fontSize: 16, fill: '#142033'}} width={72} />
            <Tooltip contentStyle={{fontSize: 16, color: '#142033'}} formatter={(value) => formatStat(Number(value))} />
            <Legend wrapperStyle={{fontSize: 16, color: '#142033'}} />
            {series.map(id => (
              <Bar key={id} dataKey={id} name={names[id]} fill={COLORS[id]} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </ChartBox>
    </div>
  );
}

function ConfusionMatrix({
  caption,
  matrix,
}: {
  caption: string;
  matrix: number[][];
}) {
  const max = Math.max(...matrix.flat());
  return (
    <TableWrap tabIndex={0} aria-label={`${caption}. Scroll horizontally if needed.`}>
      <MatrixTable>
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">True disease</th>
            {results.classes.map(item => (
              <th scope="col" key={item.id}>
                <abbr title={item.name}>{SHORT[item.id]}</abbr>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rowIndex) => (
            <tr key={results.classes[rowIndex].id}>
              <th scope="row">{results.classes[rowIndex].name}</th>
              {row.map((value, columnIndex) => {
                const tone = cellTone(value, max);
                return (
                  <td key={columnIndex} style={{background: tone.background, color: tone.color, fontWeight: 650}}>
                    {value}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </MatrixTable>
    </TableWrap>
  );
}

function FeatureSlider({
  control,
  value,
  onChange,
}: {
  control: FeatureControlSpec;
  value: number;
  onChange: (name: string, next: number) => void;
}) {
  const position = Math.max(0, control.values.indexOf(value));
  const inputId = `feature-${control.name}`;
  return (
    <ControlBlock>
      <label htmlFor={inputId}>
        {featureName(control.name)}: <strong>{value}</strong>
      </label>
      <input
        id={inputId}
        type="range"
        min={0}
        max={control.values.length - 1}
        step={1}
        value={position}
        aria-valuemin={control.values[0]}
        aria-valuemax={control.values[control.values.length - 1]}
        aria-valuenow={value}
        aria-valuetext={control.name === 'age' ? `${value} years` : String(value)}
        onChange={event => onChange(control.name, control.values[Number(event.target.value)])}
      />
    </ControlBlock>
  );
}

function ProbabilityPanel({title, probabilities}: {title: string; probabilities: number[]}) {
  const total = probabilities.reduce((sum, value) => sum + value, 0);
  let best = 0;
  probabilities.forEach((value, index) => {
    if (value > probabilities[best]) best = index;
  });
  return (
    <ProbCard>
      <h3>{title}</h3>
      <p>
        Highest predicted probability: <strong>{results.classes[best].name}</strong>, {(probabilities[best] * 100).toFixed(1)}%.
      </p>
      <div role="group" aria-label={`${title} probabilities`}>
        {results.classes.map((item, index) => {
          const percent = probabilities[index] * 100;
          return (
            <ProbRow key={item.id}>
              <span>{item.name}</span>
              <Track aria-hidden="true">
                <Fill $on={index === best} style={{width: `${percent}%`}} />
              </Track>
              <span>{percent.toFixed(1)}%</span>
            </ProbRow>
          );
        })}
      </div>
      <p>These six probabilities sum to {(total * 100).toFixed(2)}%.</p>
    </ProbCard>
  );
}

export default function App() {
  const [group, setGroup] = useState<'clinical' | 'histo'>('clinical');
  const [inputs, setInputs] = useState(startingInputs);
  const [shownModel, setShownModel] = useState<'clinical' | 'combined' | 'both'>('both');
  const clinicalProbabilities = useMemo(() => predictProba(interactiveModel.clinical, inputs), [inputs]);
  const combinedProbabilities = useMemo(() => predictProba(interactiveModel.combined, inputs), [inputs]);
  const clinicalControls = interactiveModel.controls.filter(control => control.group === 'clinical');
  const histoControls = interactiveModel.controls.filter(control => control.group === 'histopathological');

  function setInput(name: string, next: number) {
    setInputs(current => ({...current, [name]: next}));
  }

  const explored = useMemo(() => {
    const predictorKeys = Object.keys(patients[0]).filter(key => key !== 'class');
    const clinicalKeys = [...predictorKeys.slice(0, 11), predictorKeys[predictorKeys.length - 1]];
    const histoKeys = predictorKeys.slice(11, predictorKeys.length - 1);
    const counts = results.classes.map(item => ({
      id: item.id,
      name: item.name,
      short: SHORT[item.id],
      count: patients.filter(patient => patient.class === item.id).length,
    }));
    const missingAge = patients.filter(patient => patient.age === null).length;
    return {clinicalKeys, histoKeys, counts, missingAge};
  }, []);

  const rateMetrics = METRICS.filter(metric => metric.key !== 'averageLog10Likelihood');
  const cvRateChart = rateMetrics.map(metric => ({
    metric: metric.chart,
    baseline: results.crossValidationResults.baseline[metric.key].mean,
    clinical: results.crossValidationResults.clinical[metric.key].mean,
    combined: results.crossValidationResults.combined[metric.key].mean,
  }));
  const cvLikelihoodChart = [
    {
      metric: 'Log₁₀ likelihood',
      baseline: results.crossValidationResults.baseline.averageLog10Likelihood.mean,
      clinical: results.crossValidationResults.clinical.averageLog10Likelihood.mean,
      combined: results.crossValidationResults.combined.averageLog10Likelihood.mean,
    },
  ];
  const testRateChart = rateMetrics.map(metric => ({
    metric: metric.chart,
    baseline: results.testResults.baseline[metric.key],
    clinical: results.testResults.clinical[metric.key],
    combined: results.testResults.combined[metric.key],
  }));
  const testLikelihoodChart = [
    {
      metric: 'Log₁₀ likelihood',
      baseline: results.testResults.baseline.averageLog10Likelihood,
      clinical: results.testResults.clinical.averageLog10Likelihood,
      combined: results.testResults.combined.averageLog10Likelihood,
    },
  ];

  const clinicalMatrix = results.testConfusionMatrices.clinical;
  const combinedMatrix = results.testConfusionMatrices.combined;
  const classSixTotal = rowSum(clinicalMatrix[5]);
  const featureKeys = group === 'clinical' ? explored.clinicalKeys : explored.histoKeys;
  const baselineNote = results.models.find(model => model.id === 'baseline');

  return (
    <Page>
      <Skip href="#introduction">Skip to the research question</Skip>
      <Frame>
        <Hero>
          <Eyebrow>Probability for AI · Final project</Eyebrow>
          <Title>DermAI: Predicting Skin Disease Through Clinical Features</Title>
          <Subtitle>A probabilistic comparison of clinical and histopathological information.</Subtitle>
          <Notice>
            This is an educational research model. It is not a clinical diagnostic tool, and it must not be used to diagnose or treat a patient.
          </Notice>
        </Hero>

        <Nav aria-label="Page sections">
          <a href="#introduction">Introduction</a>
          <a href="#data">Dataset</a>
          <a href="#model">Model</a>
          <a href="#cross-validation">Cross-validation</a>
          <a href="#test">Test results</a>
          <a href="#explore">Explorer</a>
          <a href="#conclusion">Conclusion</a>
        </Nav>

        <Section id="introduction">
          <Heading>Introduction</Heading>
          <Kicker>Question, diseases, and data</Kicker>
          <Prose>
            <Question>
              Can we predict the type of skin disease from clinical features, and how much does adding histopathological information improve predictive performance?
            </Question>
            <p>
              The aim is to compare three stories about the same patients. The baseline always predicts the most common disease. The clinical model uses only features a clinician can record without a microscope. The combined model uses those features plus features from a skin biopsy. The tables below are the verified scores saved in model-results.json. This page does not recalculate those tables. The explorer uses a separate fit on the training patients only, so you can see how the probabilities move when the features change.
            </p>
            <p>
              Each patient has one of six class labels. The descriptions below say what those names mean in ordinary language. They are labels in this dataset, not a guide for care.
            </p>
          </Prose>
          <Grid>
            {results.classes.map(item => (
              <Card key={item.id}>
                <h3>
                  {item.id}. {item.name}
                </h3>
                <p>{DISEASE_NOTES[item.id]}</p>
              </Card>
            ))}
          </Grid>
          <Prose>
            <p>
              The dataset has {results.records} patient records, {results.predictors.combined} predictors, and {results.classes.length} classes. {results.predictors.clinical} predictors are clinical or demographic. The other {results.predictors.combined - results.predictors.clinical} are histopathological. A {results.split} split locked away {results.testRecords} records for the final test and left {results.trainingRecords} for training. The random seed was {results.randomSeed}. The test records stayed untouched until the final evaluation.
            </p>
          </Prose>
        </Section>

        <Section id="data">
          <Heading>Dataset explorer</Heading>
          <Kicker>What the {results.records} records contain</Kicker>
          <Prose>
            <p>
              Clinical information is what can be seen or asked about: the look of the skin, where it is affected, family history, and age. Histopathological information comes from tissue under a microscope. Those biopsy features are a different kind of evidence. A model that needs them cannot be used from a visual exam alone.
            </p>
          </Prose>
          <Split>
            <ClassChart rows={explored.counts} />
            <TableWrap tabIndex={0} aria-label="Class counts. Scroll horizontally if needed.">
              <Table>
                <caption>Patients in each class</caption>
                <thead>
                  <tr>
                    <th scope="col">Class</th>
                    <th scope="col">Disease</th>
                    <th scope="col">Patients</th>
                    <th scope="col">Share</th>
                  </tr>
                </thead>
                <tbody>
                  {explored.counts.map(item => (
                    <tr key={item.id}>
                      <td>{item.id}</td>
                      <td>{item.name}</td>
                      <td>{item.count}</td>
                      <td>{((item.count / patients.length) * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            </TableWrap>
          </Split>
          <Prose>
            <p>
              The classes are unequal. In this file, {explored.counts[0].name.toLowerCase()} has {explored.counts[0].count} patients and {explored.counts[5].name.toLowerCase()} has {explored.counts[5].count}. That imbalance is why accuracy alone can flatter a model that mostly predicts the common class. Macro-F1 and balanced accuracy give each disease the same weight.
            </p>
            <p>
              {explored.missingAge} records have no age. In the source file those ages were blank, and they are stored here as missing values. The fitting pipelines filled each missing age with the median age of the training rows inside that pipeline, then standardized every feature from those same training rows. The held-out test patients did not set the median or the scale. This page does not report that median, because it was computed inside each training pipeline rather than once on the whole file.
            </p>
          </Prose>
          <Field>
            <legend>Which features to list</legend>
            <ChoiceRow>
              <Choice type="button" $on={group === 'clinical'} aria-pressed={group === 'clinical'} onClick={() => setGroup('clinical')}>
                Clinical and demographic ({explored.clinicalKeys.length})
              </Choice>
              <Choice type="button" $on={group === 'histo'} aria-pressed={group === 'histo'} onClick={() => setGroup('histo')}>
                Histopathological ({explored.histoKeys.length})
              </Choice>
            </ChoiceRow>
          </Field>
          <FeatureList>
            {featureKeys.map(key => (
              <li key={key}>
                {featureName(key)}
                <span>Column name: {key}</span>
              </li>
            ))}
          </FeatureList>
        </Section>

        <Section id="model">
          <Heading>Probability and model</Heading>
          <Kicker>A story with parameters, then a score</Kicker>
          <Prose>
            <p>
              Multinomial logistic regression gives every disease its own weighted sum of the features. The parameters are the weights and the intercept in each sum. The tables report how well the finished models assigned probability. They do not list every weight. The explorer uses the training-set weights to calculate probabilities, without reprinting the full list of coefficients.
            </p>
            <p>
              Softmax turns the six sums into six probabilities that add to 1. If the scores are s1 through s6, the probability of disease k is
            </p>
          </Prose>
          <Formula>
            exp(sk) / [exp(s1) + exp(s2) + exp(s3) + exp(s4) + exp(s5) + exp(s6)]
          </Formula>
          <Prose>
            <p>
              The predicted disease is the one with the largest probability. A useful model puts high probability on the disease the patient actually has, not only on the right winning label.
            </p>
            <p>
              L2 regularization adds a penalty that grows with the square of the weights. Large weights are discouraged. In the logistic regression used for these results, C is the inverse of that penalty strength: a smaller C shrinks the weights more. The fit used C = {results.logisticRegression.C}, the {results.logisticRegression.solver} optimizer, and at most {results.logisticRegression.maxIter} iterations. Preprocessing was {results.preprocessing}.
            </p>
            <p>The score is the average log₁₀ likelihood. For n patients, if pᵢ is the probability given to patient i’s true disease,</p>
          </Prose>
          <Formula>score = (1 / n) × (log₁₀ p1 + log₁₀ p2 + … + log₁₀ pn)</Formula>
          <Prose>
            <p>
              Logarithms of probabilities are negative or zero. A higher score is closer to zero and means a better probabilistic fit. A model that put probability 1 on every true disease would score 0. Putting a tiny probability on the true disease makes the score very negative.
            </p>
            <p>{baselineNote?.log10LikelihoodNote} That note applies only to the baseline score.</p>
          </Prose>
          <Three>
            <Card>
              <h3>
                <Swatch $color={COLORS.baseline} />
                Baseline
              </h3>
              <p>
                {baselineNote?.description} Class 1 is psoriasis. It ignores the features. It is the bar the other models have to clear.
              </p>
            </Card>
            <Card>
              <h3>
                <Swatch $color={COLORS.clinical} />
                Clinical model
              </h3>
              <p>
                Multinomial logistic regression on the {results.predictors.clinical} clinical and demographic features: eleven clinical attributes, including family history, plus age.
              </p>
            </Card>
            <Card>
              <h3>
                <Swatch $color={COLORS.combined} />
                Combined model
              </h3>
              <p>
                The same kind of model on all {results.predictors.combined} predictors. The extra {results.predictors.combined - results.predictors.clinical} features are the biopsy findings.
              </p>
            </Card>
          </Three>
        </Section>

        <Section id="cross-validation">
          <Heading>Cross-validation results</Heading>
          <Kicker>Training records only</Kicker>
          <Prose>
            <p>
              On the {results.trainingRecords} training records, the analysis used {results.crossValidation.method.toLowerCase()} cross-validation: {results.crossValidation.folds} folds, repeated {results.crossValidation.repeats} times. Each round trained on part of the training data and scored the held-out fold. The test set was not used here. The table shows the mean and the standard deviation across those rounds.
            </p>
            <p>
              Accuracy is the share of patients whose predicted disease matches the true disease. Macro-F1 and balanced accuracy average across the six diseases, so a rare disease counts as much as a common one. The likelihood score judges the probabilities, not only the winning label.
            </p>
          </Prose>
          <TableWrap tabIndex={0} aria-label="Cross-validation means and standard deviations.">
            <Table>
              <caption>Cross-validation mean ± standard deviation</caption>
              <thead>
                <tr>
                  <th scope="col">Metric</th>
                  <th scope="col">Baseline</th>
                  <th scope="col">Clinical</th>
                  <th scope="col">Combined</th>
                </tr>
              </thead>
              <tbody>
                {METRICS.map(metric => (
                  <tr key={metric.key}>
                    <th scope="row">{metric.label}</th>
                    {MODEL_IDS.map(id => (
                      <td key={id}>{formatMeanSd(results.crossValidationResults[id][metric.key])}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </Table>
          </TableWrap>
          <MetricChart
            title="Mean accuracy, macro-F1, and balanced accuracy"
            data={cvRateChart}
            series={MODEL_IDS}
            label="Grouped bar chart of cross-validation means. Combined is highest, then clinical, then the baseline, on accuracy, macro-F1, and balanced accuracy."
          />
          <MetricChart
            title="Mean log₁₀ likelihood, all three models"
            data={cvLikelihoodChart}
            series={MODEL_IDS}
            label="Bar chart of cross-validation mean log10 likelihood. The baseline is near -10.4. The clinical and combined models are much closer to zero."
          />
          <MetricChart
            title="Mean log₁₀ likelihood, clinical and combined"
            data={cvLikelihoodChart}
            series={['clinical', 'combined']}
            note={`The baseline is left off this chart. Its mean is ${formatStat(results.crossValidationResults.baseline.averageLog10Likelihood.mean)}, so drawing it on the same axis hides the gap between these two models. The table above includes the baseline.`}
            label="Bar chart of the clinical and combined cross-validation log10 likelihood means only. Combined is closer to zero than clinical. The baseline is omitted here so this smaller gap is visible."
          />
          <Prose>
            <p>
              On every reported training metric, the order is the same: the combined model, then the clinical model, then the baseline. The baseline balanced accuracy stays at {formatStat(results.crossValidationResults.baseline.balancedAccuracy.mean)} with standard deviation {formatStat(results.crossValidationResults.baseline.balancedAccuracy.sd)}. That is the balanced accuracy of a rule that always chooses one class out of six. The likelihood chart uses a wide scale because the baseline score is far below the other two. The table has the exact gap between the clinical mean ({formatStat(results.crossValidationResults.clinical.averageLog10Likelihood.mean)}) and the combined mean ({formatStat(results.crossValidationResults.combined.averageLog10Likelihood.mean)}).
            </p>
          </Prose>
        </Section>

        <Section id="test">
          <Heading>Final test results</Heading>
          <Kicker>Opened once, after the models were fixed</Kicker>
          <Prose>
            <p>
              The {results.testRecords} test patients were held out until this final evaluation. They were not used to choose the weights, the age median, or the standardization. The numbers in this section are those final scores.
            </p>
          </Prose>
          <TableWrap tabIndex={0} aria-label="Final test metrics.">
            <Table>
              <caption>Held-out test metrics</caption>
              <thead>
                <tr>
                  <th scope="col">Metric</th>
                  <th scope="col">Baseline</th>
                  <th scope="col">Clinical</th>
                  <th scope="col">Combined</th>
                </tr>
              </thead>
              <tbody>
                {METRICS.map(metric => (
                  <tr key={metric.key}>
                    <th scope="row">{metric.label}</th>
                    {MODEL_IDS.map(id => (
                      <td key={id}>{formatStat(results.testResults[id][metric.key])}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </Table>
          </TableWrap>
          <MetricChart
            title="Test accuracy, macro-F1, and balanced accuracy"
            data={testRateChart}
            series={MODEL_IDS}
            label="Grouped bar chart of the final test metrics. Combined remains highest, clinical is next, and the baseline is lowest."
          />
          <MetricChart
            title="Test log₁₀ likelihood, all three models"
            data={testLikelihoodChart}
            series={MODEL_IDS}
            label="Bar chart of test log10 likelihood. Baseline is about -10.34. Clinical and combined are much closer to zero."
          />
          <MetricChart
            title="Test log₁₀ likelihood, clinical and combined"
            data={testLikelihoodChart}
            series={['clinical', 'combined']}
            note={`The baseline is left off this chart. Its test score is ${formatStat(results.testResults.baseline.averageLog10Likelihood)}. The table above includes it.`}
            label="Bar chart of the clinical and combined test log10 likelihood only. Combined is closer to zero. The baseline is omitted here so this gap is visible."
          />
          <Prose>
            <p>
              In both confusion matrices, each row is the true disease and each column is the predicted disease, in class order 1 through 6. A count on the diagonal is a correct prediction. PRP is pityriasis rubra pilaris. Scroll the tables sideways on a small screen.
            </p>
          </Prose>
          <ConfusionMatrix caption="Clinical model, test patients" matrix={clinicalMatrix} />
          <div style={{height: 16}} />
          <ConfusionMatrix caption="Combined model, test patients" matrix={combinedMatrix} />
          <Prose>
            <p>
              Clinical features already do much more than the majority-class rule. On the test set the clinical accuracy is {formatStat(results.testResults.clinical.accuracy)}, against {formatStat(results.testResults.baseline.accuracy)} for the baseline. In the clinical matrix, 11 of the 14 off-diagonal counts sit in the seborrheic dermatitis column. The chronic dermatitis row shows 5 predicted as seborrheic dermatitis and 4 predicted correctly.
            </p>
            <p>
              Adding the biopsy features changes that picture. The combined test accuracy is {formatStat(results.testResults.combined.accuracy)}, macro-F1 is {formatStat(results.testResults.combined.macroF1)}, balanced accuracy is {formatStat(results.testResults.combined.balancedAccuracy)}, and the average log₁₀ likelihood is {formatStat(results.testResults.combined.averageLog10Likelihood)}. Those four numbers are all better than the clinical model. The remaining combined-model errors in the matrix are two seborrheic dermatitis patients and one lichen planus patient predicted as pityriasis rosea.
            </p>
            <p>
              The clinical test accuracy ({formatStat(results.testResults.clinical.accuracy)}) is lower than its cross-validation mean ({formatStat(results.crossValidationResults.clinical.accuracy.mean)}). The combined test accuracy ({formatStat(results.testResults.combined.accuracy)}) stays close to its cross-validation mean ({formatStat(results.crossValidationResults.combined.accuracy.mean)}). One locked split cannot show every future patient, but it is the check the training scores did not see.
            </p>
          </Prose>
        </Section>

        <Section id="explore">
          <Heading>Explore How Clinical Features Change Disease Probabilities</Heading>
          <Kicker>Training-set weights, calculated in the browser</Kicker>
          <Disclaimer>This is an educational research demonstration, not a validated clinical diagnostic tool.</Disclaimer>
          <Prose>
            <p>
              Each disease gets its own score. The score is an intercept plus a weighted sum of the standardized features. Those weights and intercepts are the parameters of the model. Softmax turns the six scores into six probabilities that add up to 1. The disease with the largest probability is the model’s prediction. It is not a diagnosis.
            </p>
            <p>
              When you move a control, that feature’s standardized value changes, so every disease score changes. The whole distribution can shift. A high probability still depends on this small training set, on how the features were graded, and on the values you chose. It does not establish what disease a person has.
            </p>
            <p>
              The tables above stay the verified scores in model-results.json. These controls do not rewrite them. The probabilities here use weights fit on the 292 training patients only. Checked on the 74 held-out patients, that fit matched the stored clinical and combined test scores and both confusion matrices. The cross-validation table was not replaced.
            </p>
          </Prose>
          <Field>
            <legend>Which model to show</legend>
            <ChoiceRow>
              <Choice type="button" $on={shownModel === 'clinical'} aria-pressed={shownModel === 'clinical'} onClick={() => setShownModel('clinical')}>
                Clinical model
              </Choice>
              <Choice type="button" $on={shownModel === 'combined'} aria-pressed={shownModel === 'combined'} onClick={() => setShownModel('combined')}>
                Combined model
              </Choice>
              <Choice type="button" $on={shownModel === 'both'} aria-pressed={shownModel === 'both'} onClick={() => setShownModel('both')}>
                Both models
              </Choice>
              <Choice type="button" $on={false} onClick={() => setInputs(startingInputs())}>
                Reset inputs
              </Choice>
            </ChoiceRow>
          </Field>
          <ExplorerLayout>
            <div>
              <Field>
                <legend>Clinical and demographic features</legend>
                <p style={{fontFamily: 'system-ui, sans-serif', fontSize: 16, marginTop: 0}}>
                  Each slider stops only on values that occur in the dataset. The number in bold is the selected value. Age is in years. Family history is already coded 0 or 1 in the file. The other clinical features are integer grades.
                </p>
                <ControlGrid>
                  {clinicalControls.map(control => (
                    <FeatureSlider key={control.name} control={control} value={inputs[control.name]} onChange={setInput} />
                  ))}
                </ControlGrid>
              </Field>
              <Field>
                <legend>Histopathological features</legend>
                <p style={{fontFamily: 'system-ui, sans-serif', fontSize: 16, marginTop: 0}}>
                  These 22 findings require a skin sample examined under a microscope. They are not information from a clinical exam alone. Changing them updates the combined model only. The clinical model ignores every one of them.
                </p>
                <ControlGrid>
                  {histoControls.map(control => (
                    <FeatureSlider key={control.name} control={control} value={inputs[control.name]} onChange={setInput} />
                  ))}
                </ControlGrid>
              </Field>
            </div>
            <StickyPanel>
              <ProbCard>
                <h3>Selected clinical values</h3>
                <p>{clinicalControls.map(control => `${featureName(control.name)} ${inputs[control.name]}`).join('; ')}.</p>
              </ProbCard>
              {shownModel !== 'combined' ? <ProbabilityPanel title="Clinical model" probabilities={clinicalProbabilities} /> : null}
              {shownModel !== 'clinical' ? <ProbabilityPanel title="Combined model" probabilities={combinedProbabilities} /> : null}
            </StickyPanel>
          </ExplorerLayout>
        </Section>

        <Section id="conclusion">
          <Heading>Conclusion and limitations</Heading>
          <Kicker>What the comparison supports</Kicker>
          <Prose>
            <p>
              Clinical and demographic features can separate these six diseases well above a rule that always predicts psoriasis. The clinical model’s test accuracy, macro-F1, balanced accuracy, and log₁₀ likelihood are all far above the baseline. So the exam findings carry real predictive signal in this dataset.
            </p>
            <p>
              Histopathological features add more. The combined model is better than the clinical model on every reported cross-validation mean and every reported test metric. The biopsy information is valuable here. It is also harder to obtain, because it requires tissue, not only a clinical description.
            </p>
            <p>Several limits belong next to those findings.</p>
            <p>
              The whole study has {results.records} patients. That is a small sample for six diseases and {results.predictors.combined} predictors. The classes are imbalanced: {explored.counts[0].name.toLowerCase()} has {explored.counts[0].count} patients, and {explored.counts[5].name.toLowerCase()} has {explored.counts[5].count}.
            </p>
            <p>
              The pityriasis rubra pilaris row of each test matrix contains {classSixTotal} patients. Both models classify that row correctly in these matrices, but {classSixTotal} patients is too few to treat that success as settled.
            </p>
            <p>
              The results come from one stratified split with seed {results.randomSeed}. Cross-validation describes variation inside the training set. It does not create a second test set. The explorer shows how the whole probability distribution moves when a feature changes. That is not the same as naming one feature as the cause of a disease.
            </p>
            <p>
              This is an educational research model, not a clinical diagnostic tool. It does not replace a dermatologist, a biopsy, or a medical decision.
            </p>
          </Prose>
        </Section>

        <Foot>
          <p>
            Data: UCI Machine Learning Repository, Dermatology dataset, donated by Nilsel Ilter and H. Altay Guvenir.{' '}
            <a href="https://archive.ics.uci.edu/dataset/33/dermatology">archive.ics.uci.edu/dataset/33/dermatology</a>
            . Citation: Ilter, N. and Guvenir, H. (1998). Dermatology [Dataset]. https://doi.org/10.24432/C5FK5P. License: CC BY 4.0.
            Local file: dermatology.json, {patients.length} records. Model scores are the verified results in model-results.json.
          </p>
        </Foot>
      </Frame>
    </Page>
  );
}
