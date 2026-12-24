# LLMR

Research code for knowledge-oriented LLM training and evaluation (BBH, CSQA), built on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory).

## Layout

- `config/`: training and evaluation YAML configurations (`bbh/`, `csqa/`).
- `evaluation/know/`: task dataset/processing scripts for BBH and CommonsenseQA.
- `scripts/`: training/evaluation launchers and utilities.
- `src/llamafactory/`: framework sources with local modifications.

## Usage

```bash
pip install -e ".[torch,metrics]"
bash scripts/train.sh <num_gpus> <gpus> <test_yaml> <train_yaml> <merge_yaml>
bash scripts/eval.sh <num_gpus> <gpus> <eval_yaml>
```

Set `WANDB_API_KEY` in the environment if Weights & Biases logging is enabled. Benchmark datasets and evaluation JSON dumps are not tracked in this repository; prepare them from the official benchmark sources.
