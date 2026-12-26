from datasets import load_dataset

PROMPT = "\nSummarize the following conversation.\n\n{dialogue}\n\nSummary:\n"


def build_prompt(dialogue: str) -> str:
    return PROMPT.format(dialogue=dialogue)


def load_split(cfg, tokenizer, split: str):
    data = load_dataset(cfg.dataset_name, split=split)
    data = data.filter(
        lambda x: cfg.min_dialogue_chars < len(x["dialogue"]) <= cfg.max_dialogue_chars
    )

    def encode(sample):
        query = build_prompt(sample["dialogue"])
        return {
            "query": query,
            "input_ids": tokenizer(query, truncation=True).input_ids,
            "labels": tokenizer(sample["summary"], truncation=True).input_ids,
        }

    data = data.map(encode, remove_columns=["id", "topic", "dialogue"])
    return data.with_format("torch", columns=["input_ids", "labels"], output_all_columns=True)
