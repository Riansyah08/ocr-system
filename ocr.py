import torch
import torch.nn as nn

class CNNRecognizer(nn.Module):
    def __init__(self, n_classes=95):
        super(CNNRecognizer, self).__init__()
        # Simple CNN backbone
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),  # grayscale input
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, None))  # squeeze height
        )
        # Linear classifier for characters
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        feat = self.cnn(x)   # [B,128,1,W]
        feat = feat.squeeze(2).permute(2, 0, 1)  # [W,B,128]
        out = self.fc(feat)  # [W,B,n_classes]
        return out
