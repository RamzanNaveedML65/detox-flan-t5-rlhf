import argparse

from transformers import AutoTokenizer

from detox.config import Config
from detox.evaluate import summarize
from detox.models import load_adapter

EXAMPLE = "#Person1#: The delivery is late again.\n#Person2#: I am sorry. I will check the order now."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dialogue", default=EXAMPLE)
    parser.add_argument("--adapter_dir", default=Config.ppo_adapter_dir)
    args = parser.parse_args()

    cfg = Config()
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = load_adapter(cfg, args.adapter_dir).eval()
    print(summarize(model, tokenizer, [args.dialogue], cfg.max_new_tokens, "cpu")[0])


if __name__ == "__main__":
    main()
