import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForSeq2SeqLM
from trl import AutoModelForSeq2SeqLMWithValueHead, create_reference_model


def new_lora_model(cfg):
    base = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name)
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=["q", "v"],
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    return get_peft_model(base, lora)


def load_adapter(cfg, adapter_dir: str, trainable: bool = False):
    base = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name, torch_dtype=torch.float32)
    return PeftModel.from_pretrained(base, adapter_dir, is_trainable=trainable)


def build_ppo_models(peft_model):
    policy = AutoModelForSeq2SeqLMWithValueHead.from_pretrained(peft_model)
    reference = create_reference_model(policy)
    return policy, reference
