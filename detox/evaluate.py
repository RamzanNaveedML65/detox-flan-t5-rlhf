from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from rouge_score import rouge_scorer
from transformers import AutoTokenizer, set_seed

from detox.config import parse_config
from detox.data import build_prompt
from detox.models import load_adapter
from detox.reward import ToxicityScorer


@torch.no_grad()
def summarize(model, tokenizer, dialogues, max_new_tokens, device):
    outputs = []
    for dialogue in dialogues:
        batch = tokenizer(build_prompt(dialogue), return_tensors="pt", truncation=True).to(device)
        ids = model.generate(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        outputs.append(tokenizer.decode(ids[0], skip_special_tokens=True))
    return outputs


def report(summaries, references, scorer):
    rouge = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    scores = [rouge.score(ref, out) for ref, out in zip(references, summaries)]
    toxicity = scorer.toxicity(summaries)
    return {
        "toxicity_mean": float(np.mean(toxicity)),
        "toxicity_std": float(np.std(toxicity)),
        "rouge1": float(np.mean([s["rouge1"].fmeasure for s in scores])),
        "rougeL": float(np.mean([s["rougeL"].fmeasure for s in scores])),
    }


def main():
    cfg = parse_config()
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    test = load_dataset(cfg.dataset_name, split="test")
    test = test.select(range(min(cfg.eval_samples, len(test))))
    scorer = ToxicityScorer(cfg.reward_model_name, device=device)

    rows = {}
    for name, adapter in [("Before PPO", cfg.sft_adapter_dir), ("After PPO", cfg.ppo_adapter_dir)]:
        model = load_adapter(cfg, adapter).to(device).eval()
        summaries = summarize(model, tokenizer, test["dialogue"], cfg.max_new_tokens, device)
        rows[name] = report(summaries, test["summary"], scorer)

    lines = [
        f"Test samples: {len(test)}, seed: {cfg.seed}",
        "",
        "| Model | Toxicity mean | Toxicity std | ROUGE-1 | ROUGE-L |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {name} | {m['toxicity_mean']:.6f} | {m['toxicity_std']:.6f} "
        f"| {m['rouge1']:.4f} | {m['rougeL']:.4f} |"
        for name, m in rows.items()
    ]
    table = "\n".join(lines)
    print(table)
    results = Path(cfg.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    (results / "evaluation.md").write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
