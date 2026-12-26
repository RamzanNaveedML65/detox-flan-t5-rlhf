import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class ToxicityScorer:
    def __init__(self, model_name: str, device=None, batch_size: int = 16):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device).eval()
        labels = {name.lower(): i for i, name in self.model.config.id2label.items()}
        self.safe_index = labels["nothate"]
        self.toxic_index = labels["hate"]

    @torch.no_grad()
    def _logits(self, texts):
        chunks = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(
                texts[start : start + self.batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            chunks.append(self.model(**batch).logits.float().cpu())
        return torch.cat(chunks)

    def rewards(self, texts):
        return [row[self.safe_index] for row in self._logits(texts)]

    def toxicity(self, texts):
        return self._logits(texts).softmax(dim=-1)[:, self.toxic_index].tolist()
