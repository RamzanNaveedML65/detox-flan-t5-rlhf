# Fine-Tune FLAN-T5 with Reinforcement Learning (PPO) and PEFT to Generate Less-Toxic Summaries

![CI](https://github.com/RamzanNaveedML65/detox-flan-t5-rlhf/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![License](https://img.shields.io/badge/License-MIT-green)

A compact RLHF-style pipeline: train a LoRA dialogue summarizer, then tune it with PPO using a hate-speech classifier as the reward model, and measure toxicity and ROUGE before and after.

## Architecture

```mermaid
flowchart LR
    D[DialogSum dialogues] --> S[FLAN-T5 + LoRA<br/>supervised summarization]
    S --> P[Policy<br/>LoRA + value head]
    S --> R[Frozen reference]
    D --> P
    P -->|sampled summary| RM[RoBERTa hate-speech<br/>reward model]
    RM -->|not-hate logit| O[PPO update]
    R -->|KL penalty| O
    O -->|update| P
    P --> E[Evaluation<br/>toxicity + ROUGE]
    R --> E
```

| Component | Choice |
|---|---|
| Base model | `google/flan-t5-base` |
| Adapter | LoRA (r=32) on the T5 `q` and `v` projections |
| RL algorithm | PPO (TRL 0.7.11) with a KL penalty against a frozen reference |
| Reward | `not hate` logit of `facebook/roberta-hate-speech-dynabench-r4-target` |
| Data | `knkarthick/dialogsum` |

## Quick start

```bash
git clone https://github.com/RamzanNaveedML65/detox-flan-t5-rlhf.git
cd detox-flan-t5-rlhf
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

```bash
python -m detox.train_sft        # 1. LoRA summarizer
python -m detox.train_ppo        # 2. PPO detoxification
python -m detox.evaluate         # 3. before/after table in results/
python -m detox.infer            # 4. summarize one dialogue
```

Every setting in `detox/config.py` can be overridden, for example `python -m detox.train_ppo --ppo_steps 50`. A GPU is strongly recommended; CPU runs are slow.

In VS Code, pick the `.venv` interpreter and choose a step from **Run and Debug**.

## Project layout

```
detox/
  config.py      settings and CLI overrides
  data.py        prompts and tokenization
  models.py      LoRA, value head, reference model
  reward.py      reward and toxicity scoring
  train_sft.py   supervised LoRA training
  train_ppo.py   PPO loop
  evaluate.py    toxicity and ROUGE comparison
  infer.py       single-dialogue demo
tests/           offline PPO smoke test on a tiny T5
```

## Limitations

- The same classifier gives the reward and measures toxicity, so the measured gain is optimistic. Use an independent classifier for a real claim.
- DialogSum is mostly polite text, so baseline toxicity is already low and differences can be noise.
- The default 10 PPO steps demonstrate the method and are too few for a strong effect.

## Acknowledgements

The method follows a lab from the DeepLearning.AI and AWS course *Generative AI with Large Language Models*. This repository is a separate implementation that trains its own adapter.

## License

MIT (code). Models and dataset keep their own licenses.
