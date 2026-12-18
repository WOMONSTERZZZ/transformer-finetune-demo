# train.py
# 轻量中文 Transformer：先进行掩码语言建模（MLM）预训练，再进行情感分类微调。
import json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn

SEED = 7
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN = 24

POS = [
    "这部电影很好看", "剧情精彩演员出色", "体验非常满意", "服务热情效率很高",
    "产品质量很好值得购买", "我喜欢这个地方", "效果超出预期", "今天心情特别好",
    "味道鲜美分量充足", "推荐大家来体验"
]
NEG = [
    "这部电影很难看", "剧情无聊演员糟糕", "体验非常失望", "服务冷淡效率很低",
    "产品质量很差不值得买", "我讨厌这个地方", "效果远低于预期", "今天心情特别糟糕",
    "味道难吃分量很少", "不推荐大家来体验"
]

# 为了让作业可离线复现，使用内置的小型教学数据集；正式项目应替换为真实标注语料。
samples = []
for _ in range(4):
    samples.extend((s, 1) for s in POS)
    samples.extend((s, 0) for s in NEG)
random.shuffle(samples)

vocab = {"[PAD]": 0, "[MASK]": 1, "[UNK]": 2}
for ch in sorted(set("".join(s for s, _ in samples))):
    vocab[ch] = len(vocab)

def encode(text):
    ids = [vocab.get(ch, vocab["[UNK]"]) for ch in text[:MAX_LEN]]
    return ids + [vocab["[PAD]"]] * (MAX_LEN - len(ids))

X = torch.tensor([encode(s) for s, _ in samples], dtype=torch.long)
y = torch.tensor([label for _, label in samples], dtype=torch.long)

# 按类别分层划分训练集/测试集，避免测试集类别失衡。
train_ids, test_ids = [], []
for label in (0, 1):
    ids = [i for i, (_, lab) in enumerate(samples) if lab == label]
    random.shuffle(ids)
    test_ids.extend(ids[:8])
    train_ids.extend(ids[8:])
train_ids = torch.tensor(train_ids)
test_ids = torch.tensor(test_ids)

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
        self.mlm_head = nn.Linear(dim, vocab_size)
        self.classifier = nn.Linear(dim, 2)

    def encode_hidden(self, token_ids):
        padding_mask = token_ids.eq(0)
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        hidden = self.embedding(token_ids) + self.position(positions)[None, :, :]
        return self.encoder(hidden, src_key_padding_mask=padding_mask)

    def forward_mlm(self, token_ids):
        return self.mlm_head(self.encode_hidden(token_ids))

    def forward_classification(self, token_ids):
        hidden = self.encode_hidden(token_ids)
        mask = token_ids.ne(0).unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.classifier(pooled)

model = TinyTransformer(len(vocab)).to(DEVICE)

# 阶段一：MLM 自监督预训练（随机遮盖约 15% 的非 PAD 字符）。
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
for step in range(100):
    batch = X[train_ids].to(DEVICE)
    masked_input = batch.clone()
    selected = (torch.rand(batch.shape, device=DEVICE) < 0.15) & batch.ne(0)
    labels = batch.clone()
    labels[~selected] = -100
    masked_input[selected] = vocab["[MASK]"]
    logits = model.forward_mlm(masked_input)
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, len(vocab)), labels.reshape(-1), ignore_index=-100
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# 阶段二：在情感标签上微调整个编码器和分类头。
optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
for epoch in range(60):
    model.train()
    shuffled = train_ids[torch.randperm(len(train_ids))]
    for batch_ids in shuffled.split(16):
        batch_x = X[batch_ids].to(DEVICE)
        batch_y = y[batch_ids].to(DEVICE)
        logits = model.forward_classification(batch_x)
        loss = nn.functional.cross_entropy(logits, batch_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    test_x = X[test_ids].to(DEVICE)
    test_y = y[test_ids].to(DEVICE)
    predictions = model.forward_classification(test_x).argmax(1)
    accuracy = (predictions == test_y).float().mean().item()

out = Path(__file__).parent / "artifacts"
out.mkdir(exist_ok=True)
torch.save(model.cpu().state_dict(), out / "model.pt")
(out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
metrics = {
    "seed": SEED, "device": DEVICE, "samples": len(samples),
    "train_samples": len(train_ids), "test_samples": len(test_ids),
    "mlm_pretrain_steps": 100, "finetune_epochs": 60,
    "test_accuracy": round(accuracy, 4)
}
(out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print("训练完成")
print(f"设备: {DEVICE}")
print(f"样本数: {len(samples)}（训练 {len(train_ids)} / 测试 {len(test_ids)}）")
print("MLM 预训练: 100 steps；分类微调: 60 epochs")
print(f"测试集准确率: {accuracy:.2%}")
print(f"模型与词表已保存至: {out}")
