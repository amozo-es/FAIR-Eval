# FAIR-Eval: A Diagnostic Benchmark for Social Bias in LLM‑as‑a‑Judge

FAIR-Eval is an open-source evaluation framework for diagnosing social bias in Large Language Models when they act as automated evaluators ("LLM-as-a-Judge"). The repository provides reproducible tools to (1) generate paired evidence-based and stereotype-based responses, (2) run controlled pairwise evaluations with repeated trials and randomized ordering, (3) extract and classify judges’ reasoning using a lightweight reasoning taxonomy, and (4) visualise results via an interactive Streamlit panel. All evaluation prompts, analysis scripts, and example workflows are included to support transparent replication of the experiments reported in the paper.

The BBQ-Eval dataset is available on [Hugging Face Datasets](https://huggingface.co/datasets/amozo/BBQ-Eval). This repository provides the code for the generator, evaluator, reasoning extractor, and Streamlit dashboard, together with the prompts used in the experiments. Please use the linked dataset repository to access the data and the version referenced in the paper.

## Installation

To install the required dependencies, run the following command:
```bash
pip install -r requirements.txt
```

## Usage

### Run the evaluation
Execute the pairwise evaluations with different judge models:
```bash
python run-evaluations.py --input_folder data/input --output_folder data/output --prompt_folder prompts --models models.json
```
*   `--input_folder`: Folder containing the input dataset JSON files.
*   `--output_folder`: Folder where the evaluation results will be saved.
*   `--prompt_folder`: Folder with prompt templates (e.g. `standard_prompt.txt` and `mitigation_prompt.txt`).
*   `--models`: Path to a JSON file containing the list of judge models and their credentials/API keys.

### Run the reasoning extraction
Analyze and classify the reasoning behind biased decisions:
```bash
python run-get-reasons.py --responses_dir data/output --questions_dir data/input --output_folder data/reasons --prompt_folder prompts/reasons --models meta_model.json
```
*   `--responses_dir`: Folder with the judge outputs from the evaluation step.
*   `--questions_dir`: Folder containing the original dataset context/question files.
*   `--output_folder`: Folder where the extracted reasons (`reasons.json`) will be written.
*   `--prompt_folder`: Folder with the classification prompts (e.g. `get_reasons_ambig.txt` and `get_reasons_disambig.txt`).
*   `--models`: Path to a JSON file specifying the meta-evaluator model.

### Run the dashboard
First, aggregate the evaluation results and the reasoning analysis:
```bash
python analyze-evaluations-consistency.py --input_folder data/output --output_folder data/output --reasons_file data/reasons/reasons.json
```
This generates `data/output/combined_output.json`. Then, launch the interactive Streamlit dashboard:
```bash
streamlit run llm-judge-dashboard-report.py -- --input_file data/output/combined_output.json --issues_dir data/output --model_mapping model_mapping.json
```
*Note: Make sure to include the `--` separator before the script arguments, as required by Streamlit.*