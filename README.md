# Transformer Fine-tuning Demo (Render)

中文情感分析演示：轻量 Transformer + Gradio。

## Render 部署

1. 将此目录中的全部文件和 `artifacts/` 文件夹上传到 GitHub 仓库根目录。
2. 在 Render 中选择 New -> Web Service，连接该 GitHub 仓库。
3. Runtime 选择 Python 3。
4. Build Command：`pip install -r requirements.txt`
5. Start Command：`python app.py`
6. 选择 Free 实例并部署。

应用会监听 Render 提供的 `PORT` 环境变量，并绑定 `0.0.0.0`。

注意：免费实例会在空闲一段时间后休眠；首次访问可能需要等待唤醒。小型 Transformer + PyTorch 对免费实例内存有要求，若构建或启动因内存不足失败，需要查看 Render Logs，不能将未成功的部署视为已上线。

## 本地训练（可选）

如果已有 `artifacts/`，无需重新训练。若要重新训练：
`pip install -r requirements.txt && python train.py`
