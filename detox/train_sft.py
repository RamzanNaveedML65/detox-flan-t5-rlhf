from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from detox.config import parse_config
from detox.data import load_split
from detox.models import new_lora_model


def main():
    cfg = parse_config()
    set_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    train = load_split(cfg, tokenizer, "train").with_format(
        "torch", columns=["input_ids", "labels"]
    )
    model = new_lora_model(cfg)
    model.print_trainable_parameters()

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir="outputs/sft-checkpoints",
            max_steps=cfg.sft_steps,
            per_device_train_batch_size=cfg.sft_batch_size,
            learning_rate=cfg.sft_learning_rate,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            seed=cfg.seed,
        ),
        train_dataset=train,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    trainer.train()
    model.save_pretrained(cfg.sft_adapter_dir)
    print(f"Saved adapter to {cfg.sft_adapter_dir}")


if __name__ == "__main__":
    main()
