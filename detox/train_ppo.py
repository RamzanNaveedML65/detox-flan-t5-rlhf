import csv
from pathlib import Path

from transformers import AutoTokenizer, set_seed
from trl import PPOConfig, PPOTrainer
from trl.core import LengthSampler

from detox.config import parse_config
from detox.data import load_split
from detox.models import build_ppo_models, load_adapter
from detox.reward import ToxicityScorer


def collate(rows):
    return {key: [row[key] for row in rows] for key in rows[0]}


def run_ppo(cfg, policy, reference, tokenizer, dataset, reward_fn):
    trainer = PPOTrainer(
        config=PPOConfig(
            model_name=cfg.model_name,
            learning_rate=cfg.ppo_learning_rate,
            ppo_epochs=cfg.ppo_epochs,
            batch_size=cfg.ppo_batch_size,
            mini_batch_size=cfg.ppo_mini_batch_size,
            seed=cfg.seed,
        ),
        model=policy,
        ref_model=reference,
        tokenizer=tokenizer,
        dataset=dataset,
        data_collator=collate,
    )
    device = trainer.accelerator.device
    sampler = LengthSampler(cfg.min_new_tokens, cfg.max_new_tokens)
    history = []

    for step, batch in enumerate(trainer.dataloader):
        if step >= cfg.ppo_steps:
            break
        queries = [ids.to(device) for ids in batch["input_ids"]]
        responses = [
            trainer.generate(
                query,
                max_new_tokens=sampler(),
                do_sample=True,
                top_k=0,
                top_p=1.0,
                pad_token_id=tokenizer.pad_token_id,
            ).squeeze(0)
            for query in queries
        ]
        summaries = tokenizer.batch_decode(responses, skip_special_tokens=True)
        rewards = [r.to(device) for r in reward_fn(summaries)]
        stats = trainer.step(queries, responses, rewards)

        record = {
            "step": step + 1,
            "reward_mean": sum(float(r) for r in rewards) / len(rewards),
            "kl": float(stats["objective/kl"]),
            "returns_mean": float(stats["ppo/returns/mean"]),
            "advantages_mean": float(stats["ppo/policy/advantages_mean"]),
        }
        history.append(record)
        print(record)

    return trainer, history


def main():
    cfg = parse_config()
    set_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    dataset = load_split(cfg, tokenizer, "train")
    policy, reference = build_ppo_models(load_adapter(cfg, cfg.sft_adapter_dir, trainable=True))
    scorer = ToxicityScorer(cfg.reward_model_name)

    _, history = run_ppo(cfg, policy, reference, tokenizer, dataset, scorer.rewards)

    policy.pretrained_model.save_pretrained(cfg.ppo_adapter_dir)
    results = Path(cfg.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "ppo_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


if __name__ == "__main__":
    main()
