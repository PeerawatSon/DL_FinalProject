import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=3, out_channels=6, 
            kernel_size=5, stride=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        # Input 224x224: 
        # Conv1(5x5) -> 220x220 -> Pool(2x2) -> 110x110
        # Conv2(5x5) -> 106x106 -> Pool(2x2) -> 53x53
        self.fc1 = nn.Linear(16 * 53 * 53, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        out = self.pool(F.relu(self.conv1(x)))
        out = self.pool(F.relu(self.conv2(out)))
        out = torch.flatten(out, 1) # flatten all dimensions except batch
        out = F.relu(self.fc1(out))
        out = F.relu(self.fc2(out))
        out = self.fc3(out)
        return out
    

class CoffeeBeanCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(CoffeeBeanCNN, self). __init__()
        
        def conv_block(in_f, out_f):
            return nn.Sequential(
                nn.Conv2d(in_f, out_f, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_f),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )

        # Input 224x224
        self.block1 = conv_block(3, 32)    # 112x112
        self.block2 = conv_block(32, 64)   # 56x56
        self.block3 = conv_block(64, 128)  # 28x28
        self.block4 = conv_block(128, 256) # 14x14
        self.block5 = conv_block(256, 512) # 7x7
        
        # Global Average Pooling reduces spatial dimensions to 1x1
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        
        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.gap(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x

class DropoutCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(DropoutCNN, self).__init__()
        
        # Block 1 
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 2
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 3
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Classification Layer
        # ภาพ 224x224 ผ่าน Pooling (หาร 2) จำนวน 3 ครั้ง จะเหลือขนาด 28x28
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 28 * 28, 64)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        
        # Output Layer มี 5 โหนด (สำหรับ 5 คลาส)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
