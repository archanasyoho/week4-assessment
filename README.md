# Week 4 Assessment – LLM Fundamentals

This project covers four assessment tasks related to Large Language Models (LLMs), their capabilities, transformer concepts, and prompt engineering.

## Project Structure

- `data/` – Input datasets and prompt examples.
- `src/` – Python scripts for all four tasks.
- `reports/` – Generated outputs and assessment results.

## Task Overview

**Task 1 – Model Comparison and Cost Estimation**

Compares different LLM models based on their features, context windows, strengths, and pricing. Also performs token counting and estimates API usage costs.

**Task 2 – LLM Capabilities and Limitations**

Explores different LLM capabilities, including text generation, summarization, translation, and other tasks. Evaluates model responses and identifies their limitations and safeguards.

**Task 3 – Transformer Concepts**

Demonstrates key transformer concepts, including attention mechanisms, single-head and multi-head attention, positional encoding, and encoder-decoder architecture.

**Task 4 – Prompt Engineering Toolkit**

Compares different prompting techniques, evaluates classification and reasoning performance, tests sampling settings, and validates structured JSON and resume extraction outputs.

## Setup

Python 3.12 is recommended.

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

**Windows Command Prompt:**

```bat
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

**Git Bash:**

```bash
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

## API Configuration

Tasks 2 and 4 require a Gemini API key. Create a local `.env` file in the project root:

```text
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Keep your actual API key private. Do not share the `.env` file.

## Run the Tasks

Run the following commands from the project root:

```bash
python src/Task_1_model_comparison.py
python src/Task_1_models_tokens_cost.py
python src/Task_2_capabilities_lab.py
python src/Task_3_transformer_concepts.py
python src/Task_4_prompt_engineering.py
```

## Reports

Generated outputs are saved under the respective folders in `reports/Task_1` through `reports/Task_4`. These reports provide the results and evidence for each assessment task.

## Notes

- Task 1 uses local calculations and does not require an API key.
- Tasks 2 and 4 use the Gemini API.
- Task 3 uses NumPy and Matplotlib and may download Hugging Face models for its examples.
- Task 1 token counts use `tiktoken` with `cl100k_base`; counts may vary across tokenizers.
- Cost estimates are based on the configured assumptions and should not be treated as live provider prices.
