# FATP-R (Linguistic Failure-Aware Translation Planning and Reasoning)

## Key Features

- **Linguistic Failure Risk Estimation**: Predicts entity inconsistency, pronoun ambiguity, terminology drift, and structural divergence before translation, incorporating failure severity and predictive uncertainty.
- **Risk-Guided Translation Planning**: Constructs structured plans containing entity mappings, pronoun assignments, terminology constraints, and structural instructions.
- **Retrieval-Augmented Plan Memory**: Retrieves the top-k similar verified plans using cosine similarity and ranks generated plan candidates using likelihood and risk-weighted constraint coverage.
- **Constraint-Guided Translation Reasoning**: Uses attention over linguistic constraints to condition autoregressive translation generation.
- **Translation Verification**: Estimates satisfaction probabilities for the four linguistic constraint categories; verification is diagnostic in this implementation.
- **Joint Optimization**: Combines translation, failure estimation, planning, and verification losses in a single training objective.
- **Distant Low-Resource Language Support**: Supports English-to-Urdu, Bengali, Tamil, Persian, Pashto, and Kazakh sentence-level translation.

## Overview
This repository implements the framework described in *Linguistic Failure-Aware Planning and Reasoning for LLMs Translation in Distant Low-Resource Language Pairs*. FATP-R estimates sentence-level linguistic failure risk, generates structured translation plans, and performs constraint-guided reasoning and verification.
```bash
pip install -r requirements.txt

## Dataset
Training: [OPUS](https://opus.nlpl.eu/) OpenSubtitles, GlobalVoices, GNOME, Ubuntu and Tatoeba. Evaluation: [FLORES-200](https://github.com/facebookresearch/flores). Exact original corpus versions and counts are not available. Download limits and splits in the implementation are configurable defaults, not reported experimental counts.

```bash
python -m fatpr.dataset opus --output data/parallel.jsonl
python -m fatpr.dataset flores --output data/flores.jsonl
python -m fatpr.dataset preprocess
python -m fatpr.dataset label --input data/train_parallel.jsonl --output data/draft_labels.jsonl
```

## Pretrained models
| Model | Hugging Face repository | Configuration |
|---|---|---|
| LLaMA-3.1-8B-Instruct | meta-llama/Llama-3.1-8B-Instruct | configs/llama31_8b.yaml |
| Aya-23-8B | CohereForAI/aya-23-8B | configs/aya23_8b.yaml |
| Qwen2.5-14B-Instruct | Qwen/Qwen2.5-14B-Instruct | configs/qwen25_14b.yaml |


## Usage
### 1. Linguistic supervision and verified plan memory
```bash
python -m fatpr.dataset annotate --input data/reviewed.jsonl --output data/train.jsonl
python -m fatpr.dataset memory --input data/train.jsonl --output plans/memory.jsonl
python -m fatpr.dataset retrieve --config configs/llama31_8b.yaml --input data/train.jsonl --output data/llama31_8b_retrieved.jsonl
```

### 2. Joint FATP-R training
```bash
torchrun --standalone --nproc_per_node=8 -m fatpr.utils
accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 -m fatpr.train --config configs/llama31_8b.yaml
```

### 3. Model evaluation
```bash
python -m fatpr.evaluate --config configs/llama31_8b.yaml --input data/flores.jsonl --output outputs/llama
python -m fatpr.inference --config configs/llama31_8b.yaml --source 'The committee approved the proposal.' --lang ur
```


### 4. Baselines
```bash
python -m fatpr.baselines m2m100 --output outputs/m2m100.jsonl
python -m fatpr.baselines nllb --output outputs/nllb.jsonl
python -m fatpr.baselines direct --model meta-llama/Llama-3.1-8B-Instruct --output outputs/direct.jsonl
python -m fatpr.evaluate --predictions outputs/direct.jsonl --output outputs/direct_metrics.json
```
Other LLM methods: cot, refine, verify, plan.

### 5. Analysis
```bash
python -m fatpr.experiments ablation --config configs/llama31_8b.yaml --output outputs/ablation
python -m fatpr.experiments threshold --config configs/llama31_8b.yaml --output outputs/threshold
python -m fatpr.experiments memory --config configs/llama31_8b.yaml --output outputs/memory
python -m fatpr.experiments efficiency --config configs/llama31_8b.yaml
python -m unittest discover -s tests -v
```
Failure and verification analyses accept annotated prediction files via --input.

## Key Parameters

- `model`: Supported LLMs (LLaMA-3.1-8B, Aya-23-8B, Qwen2.5-14B).
- `--lang`: Target language code (`ur`, `bn`, `ta`, `fa`, `ps`, `kk`).
- `--threshold`: Linguistic failure risk threshold for translation planning.
- `top_k`: Number of retrieved translation plans.
- `lambda_risk` / `lambda_plan` / `lambda_verify`: Joint optimization loss weights.
- `epochs`: Number of training epochs.
- `beam_size`: Beam search width for translation generation.


