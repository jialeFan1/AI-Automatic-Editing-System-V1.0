import os
import torch
import numpy as np
from tacotron2.loader import DataLoader
from tacotron2.model import Tacotron2
from tacotron2.loss import Tacotron2Loss

# 配置训练参数
hparams = {
    'epochs': 100,
    'batch_size': 16,
    'learning_rate': 1e-3,
    'checkpoint_dir': 'checkpoints'
}

os.makedirs(hparams['checkpoint_dir'], exist_ok=True)

# 加载数据
train_loader = DataLoader('data/train/preprocessed', 'data/train/transcripts.txt', batch_size=hparams['batch_size'])
val_loader = DataLoader('data/val/preprocessed', 'data/val/transcripts.txt', batch_size=hparams['batch_size'])

# 初始化模型
tacotron2 = Tacotron2().cuda()
optimizer_tacotron2 = torch.optim.Adam(tacotron2.parameters(), lr=hparams['learning_rate'])
criterion_tacotron2 = Tacotron2Loss()

# 训练 Tacotron 2 模型
for epoch in range(hparams['epochs']):
    tacotron2.train()
    for mel, text in train_loader:
        mel, text = mel.cuda(), text.cuda()
        optimizer_tacotron2.zero_grad()
        mel_pred, postnet_pred, stop_pred, alignments = tacotron2(text, mel)
        loss = criterion_tacotron2(mel_pred, postnet_pred, stop_pred, mel)
        loss.backward()
        optimizer_tacotron2.step()

    tacotron2.eval()
    with torch.no_grad():
        val_loss = 0
        for mel, text in val_loader:
            mel, text = mel.cuda(), text.cuda()
            mel_pred, postnet_pred, stop_pred, alignments = tacotron2(text, mel)
            loss = criterion_tacotron2(mel_pred, postnet_pred, stop_pred, mel)
            val_loss += loss.item()

    print(f"Epoch {epoch + 1}/{hparams['epochs']}, Training Loss: {loss.item()}, Validation Loss: {val_loss / len(val_loader)}")

    # 保存模型
    torch.save(tacotron2.state_dict(), os.path.join(hparams['checkpoint_dir'], f'tacotron2_epoch_{epoch + 1}.pth'))
