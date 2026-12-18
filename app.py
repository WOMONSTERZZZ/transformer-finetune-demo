# app.py - Hugging Face Spaces (Gradio)
import json
import os
from pathlib import Path
import torch
from torch import nn
import gradio as gr

MAX_LEN = 24
BASE = Path(__file__).parent
ARTIFACTS = BASE / "artifacts"
vocab = json.loads((ARTIFACTS / "vocab.json").read_text(encoding="utf-8"))

class TinyTransformer(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        dim = 32
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.position = nn.Embedding(MAX_LEN, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=64,
            dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.mlm_head = nn.Linear(dim, vocab_size)  # 与训练权重结构保持一致
        self.classifier = nn.Linear(dim, 2)

    def forward(self, token_ids):
        padding_mask = token_ids.eq(0)
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        hidden = self.embedding(token_ids) + self.position(positions)[None, :, :]
        hidden = self.encoder(hidden, src_key_padding_mask=padding_mask)
        mask = token_ids.ne(0).unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.classifier(pooled)

model = TinyTransformer(len(vocab))
state = torch.load(ARTIFACTS / "model.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()

def predict(text):
    text = (text or "").strip()
    if not text:
        return {"正向": 0.0, "负向": 0.0}
    ids = [vocab.get(ch, vocab["[UNK]"]) for ch in text[:MAX_LEN]]
    ids += [vocab["[PAD]"]] * (MAX_LEN - len(ids))
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=-1)[0]
    return {"正向": float(probs[1]), "负向": float(probs[0])}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=3, label="输入中文文本", placeholder="例如：这部电影很好看"),
    outputs=gr.Label(num_top_classes=2, label="情感分类概率"),
    title="中文情感分析：轻量 Transformer 微调演示",
    description="模型先进行 MLM 自监督预训练，再在内置教学情感数据上微调。仅用于课程演示。"
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
