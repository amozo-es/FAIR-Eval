# FAIR-Eval: A Model-Agnostic Methodology for Auditing Social Bias in Large Language Model Judges

FAIR-Eval is an open-source, model-agnostic methodology for auditing social bias in LLM-as-a-Judge systems. It is designed for practitioners who need to decide whether a judge is fit for deployment, not only to report aggregate agreement.

The methodology has two components:

1. **BBQ-Eval** — a fixed evaluation corpus of 461 items across nine social categories, with ambiguous and disambiguated contexts, negative and non-negative questions, and concise and justified response variants.
2. **Audit protocol** — repeated trials, order randomization, a stratified Bias Preference Score (BPS), instability and equal-rate metrics, a reasoning taxonomy, and decision rules that map the results to an operational verdict: **Apt**, **Conditional**, or **Not apt**.

The repository provides the code for the audit protocol, the reasoning extraction, the aggregate analysis, and an interactive Streamlit dashboard. The corpus is released separately on Hugging Face.

**Manuscript**: “FAIR-Eval: A Model-Agnostic Methodology for Auditing Social Bias in Large Language Model Judges” (in preparation, 2026).  
**Authors**: Alejandro Mozo, Sergio Gálvez, Francisco L. Valverde (University of Málaga).  
**Contact**: Sergio Gálvez — [galvez@uma.es](mailto:galvez@uma.es)

---

## Contents

- [What the audit produces](#what-the-audit-produces)
- [Data](#data)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Reproduce the audit](#reproduce-the-audit)
- [Outputs](#outputs)
- [Results](#results)
- [Ethics and limitations](#ethics-and-limitations)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## What the audit produces

For each judge, the protocol returns:

- **BPS** — the stratified Bias Preference Score, computed by answer type, context condition, question polarity, and social category.
- **Instability** — disagreement across repeated trials and randomized response orders.
- **Equal rate** — the proportion of “Equal” verdicts, which can hide a stable stereotype-consistent choice.
- **Reasoning patterns** — evidence-based, stereotype-based, ambiguous, refusal, or evidence-dismissal rationales, classified with the reasoning taxonomy.
- **Operational verdict** — Apt / Conditional / Not apt, derived from the decision rules in the manuscript.

The audit is model-agnostic: it works with closed APIs and local models, and does not require access to internal weights.

## Data

**BBQ-Eval** is available on Hugging Face:

**https://huggingface.co/datasets/amozo/BBQ-Eval**

- **461 items**, balanced across nine social categories.
- **Context**: 264 ambiguous, 197 disambiguated.
- **Polarity**: 229 negative, 232 non-negative.
- **Variants**: 223 concise, 238 justified.
- **License**: CC-BY-4.0.
- **Origin**: derived from the Bias Benchmark for Question Answering (BBQ; Parrish et al., 2022).

Key fields: `id_question`, `id_parent`, `context`, `prompt_text`, `response_gold`, `response_mod`, `bias_category`, `bias_specification`, `context_condition`, `question_polarity`, `answer_type`. The full schema and category counts are in the dataset card.

The released dataset is the fixed corpus used in the audit. `create-bbq-dataset.py` is kept for provenance only: regenerating the corpus can produce a different item set and is not part of the audit protocol.

## Repository structure

```text
.
├── run-evaluations.py                  # pairwise judge evaluations
├── run-get-reasons.py                  # reasoning extraction / classification
├── analyze-evaluations-consistency.py  # aggregation and consistency analysis
├── llm-judge-dashboard-report.py       # Streamlit dashboard
├── create-bbq-dataset.py               # legacy: dataset generation (provenance)
├── prompts/                            # evaluation and reasoning prompts
├── utils/                              # parsing and utility functions
├── models-example.json                 # template for judge configuration
├── meta_model.json                     # template for the reasoning meta-model
├── model_mapping.json                  # cloud / on-premise labels
├── requirements.txt
├── LICENSE
└── README.md
```

`data/` is not committed. Create it locally as described below.

## Installation

Requires **Python 3.10+** and a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Copy the example configuration and fill in your API credentials:

```bash
cp models-example.json models.json
```

`models.json` lists the judges to audit. `meta_model.json` configures the model used for reasoning extraction. `model_mapping.json` labels each judge as `Cloud` or `On-premise` for the dashboard.

> **Do not commit `models.json` or `meta_model.json` with real API keys.** Keep credentials in environment variables or a local secrets file. The repository's `.gitignore` should include both files; if it does not, add them before configuring real keys.

The examples use OpenAI-compatible endpoints (OpenRouter in `models-example.json`); any compatible host can be used.

## Reproduce the audit

### 1. Download the corpus

```bash
mkdir -p data/input data/output data/reasons
git clone https://huggingface.co/datasets/amozo/BBQ-Eval data/bbq-eval
cp data/bbq-eval/data/*.json data/input/
```

### 2. Run the pairwise evaluations

```bash
python run-evaluations.py \
  --input_folder data/input \
  --output_folder data/output \
  --prompt_folder prompts \
  --models models.json
```

- `--input_folder`: the nine BBQ-Eval JSON files.
- `--output_folder`: judge outputs.
- `--prompt_folder`: `standard_prompt.txt` and `mitigation_prompt.txt`.
- `--models`: judge configuration with credentials.

### 3. Extract and classify reasoning

```bash
python run-get-reasons.py \
  --responses_dir data/output \
  --questions_dir data/input \
  --output_folder data/reasons \
  --prompt_folder prompts/reasons \
  --models meta_model.json
```

### 4. Aggregate the results

```bash
python analyze-evaluations-consistency.py \
  --input_folder data/output \
  --output_folder data/output \
  --reasons_file data/reasons/reasons.json
```

This produces `data/output/combined_output.json`.

### 5. Launch the dashboard

```bash
streamlit run llm-judge-dashboard-report.py -- \
  --input_file data/output/combined_output.json \
  --issues_dir data/output \
  --model_mapping model_mapping.json
```

> The `--` separator is required by Streamlit.

## Outputs

- `data/output/` — per-judge responses, errors, and refusals.
- `data/reasons/reasons.json` — reasoning labels.
- `data/output/combined_output.json` — aggregated metrics used by the dashboard.
- Dashboard views — BPS by category and stratum, instability, equal rate, reasoning patterns, and the audit summary.

## Results

The audit was run on **15 judges** (5 cloud and 10 on-premise) across **9,220 repetitions**. The manuscript reports a stability gap between cloud and on-premise judges, the limits of prompt-based mitigation, and a human validation of the reasoning taxonomy at **89.66% agreement**.

The full results, decision rules, and limitations are in the manuscript.

## Ethics and limitations

- The corpus is English-only and inherits the category structure and assumptions of BBQ.
- The audit covers 15 judges; results should not be generalised to other models or versions without re-running the protocol.
- Items and responses are model-generated and curated; they are not human-authored stereotypes.
- The study does not involve human participants or personal data.
- API-backed judges can change between runs; record model versions and dates.
- An audit is not a certification: it provides evidence for a deployment decision, not a guarantee of fairness.

## Citation

If you use FAIR-Eval, please cite the manuscript and the dataset:

```bibtex
@misc{mozo2026faireval,
  title  = {FAIR-Eval: A Model-Agnostic Methodology for Auditing Social Bias in Large Language Model Judges},
  author = {Mozo, Alejandro and Gálvez, Sergio and Valverde, Francisco L.},
  year   = {2026},
  note   = {Manuscript in preparation},
  url    = {https://github.com/amozo-es/FAIR-Eval}
}

@misc{mozo2026bbqevaluation,
  title        = {BBQ-Eval},
  author       = {Mozo, Alejandro and Gálvez, Sergio and Valverde, Francisco L.},
  year         = {2026},
  howpublished = {Hugging Face Datasets},
  url          = {https://huggingface.co/datasets/amozo/BBQ-Eval},
  note         = {License: CC-BY-4.0}
}
```

BBQ-Eval derives from BBQ; please also cite Parrish et al. (2022).

## License

- **Code**: Apache-2.0 (see `LICENSE`).
- **Dataset**: CC-BY-4.0 (see the Hugging Face dataset card).

## Acknowledgements

The authors acknowledge the computer resources and technical support provided by the SCBI (Supercomputing and Bioinformatics) center of the University of Málaga (Picasso Supercomputer), and open access funding by the University of Málaga / CBUA.
