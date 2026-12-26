import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

from detox.config import Config
from detox.models import build_ppo_models
from detox.train_ppo import run_ppo


def tiny_tokenizer():
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, **{f"w{i}": i + 3 for i in range(29)}}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )


def test_one_ppo_step_updates_adapter():
    torch.manual_seed(0)
    base = T5ForConditionalGeneration(
        T5Config(
            vocab_size=32, d_model=16, d_ff=32, d_kv=8, num_layers=1, num_heads=2,
            decoder_start_token_id=0,
        )
    )
    lora = LoraConfig(r=4, target_modules=["q", "v"], task_type=TaskType.SEQ_2_SEQ_LM)
    policy, reference = build_ppo_models(get_peft_model(base, lora))
    before = {n: p.detach().clone() for n, p in policy.named_parameters() if "lora_" in n}

    data = Dataset.from_dict({"input_ids": [[3, 4, 5, 1]] * 4}).with_format("torch")
    cfg = Config(
        ppo_steps=1, ppo_batch_size=4, ppo_mini_batch_size=2,
        ppo_learning_rate=1e-2, min_new_tokens=4, max_new_tokens=8,
    )
    reward_fn = lambda texts: [torch.tensor(float(i)) for i in range(len(texts))]
    _, history = run_ppo(cfg, policy, reference, tiny_tokenizer(), data, reward_fn)

    after = dict(policy.named_parameters())
    assert len(history) == 1
    assert any(not torch.equal(before[n], after[n].detach().cpu()) for n in before)
