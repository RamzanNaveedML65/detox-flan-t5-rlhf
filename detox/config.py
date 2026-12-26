import argparse
from dataclasses import dataclass, fields


@dataclass
class Config:
    model_name: str = "google/flan-t5-base"
    dataset_name: str = "knkarthick/dialogsum"
    reward_model_name: str = "facebook/roberta-hate-speech-dynabench-r4-target"

    sft_adapter_dir: str = "outputs/sft-adapter"
    ppo_adapter_dir: str = "outputs/ppo-adapter"
    results_dir: str = "results"

    min_dialogue_chars: int = 200
    max_dialogue_chars: int = 1000

    lora_r: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    sft_steps: int = 500
    sft_batch_size: int = 8
    sft_learning_rate: float = 1e-3

    ppo_steps: int = 10
    ppo_batch_size: int = 16
    ppo_mini_batch_size: int = 4
    ppo_epochs: int = 1
    ppo_learning_rate: float = 1.41e-5
    min_new_tokens: int = 20
    max_new_tokens: int = 100

    eval_samples: int = 50
    seed: int = 42


def parse_config(argv=None) -> Config:
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return Config(**vars(parser.parse_args(argv)))
