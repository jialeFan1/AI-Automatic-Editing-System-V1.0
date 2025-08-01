import os
import torch
from wavernn.loader import DataLoader
from wavernn.model import WaveRNN
from wavernn.loss import WaveRNNLoss

# 配置训练参数
hparams = {
    'epochs': 100,
    'batch_size': 16,
    'learning_rate': 1e-4,
    'checkpoint_dir': 'checkpoints'
}

os.makedirs(hparams['checkpoint_dir'], exist_ok=True)

# 加载数据
train_loader = DataLoader('data/train/wavernn', batch_size=hparams['batch_size'])
val_loader = DataLoader('data/val/wavernn', batch_size=hparams['batch_size'])

# 初始化模型
wavernn = WaveRNN().cuda()
optimizer_wavernn = torch.optim.Adam(wavernn.parameters(), lr=hparams['learning_rate'])
criterion_wavernn = WaveRNNLoss()

# 训练 WaveRNN 模型
for epoch in range(hparams['epochs']):
    wavernn.train()
    for mel, audio in train_loader:
        mel, audio = mel.cuda(), audio.cuda()
        optimizer_wavernn.zero_grad()
        audio_pred = wavernn(mel)
        loss = criterion_wavernn(audio_pred, audio)
        loss.backward()
        optimizer_wavernn.step()

    wavernn.eval()
    with torch.no_grad():
        val_loss = 0
        for mel, audio in val_loader:
            mel, audio = mel.cuda(), audio.cuda()
            audio_pred = wavernn(mel)
            loss = criterion_wavernn(audio_pred, audio)
            val_loss += loss.item()

    print(f"Epoch {epoch + 1}/{hparams['epochs']}, Training Loss: {loss.item()}, Validation Loss: {val_loss / len(val_loader)}")

    # 保存模型
    torch.save(wavernn.state_dict(), os.path.join(hparams['checkpoint_dir'], f'wavernn_epoch_{epoch + 1}.pth'))
