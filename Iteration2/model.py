import torch
import torch.nn as nn
import torchvision.models as models

class PretrainedResNet18(nn.Module):
    def __init__(self, num_classes=5, fine_tune=False):
        super(PretrainedResNet18, self).__init__()
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        if not fine_tune:
            for param in self.resnet.parameters():
                param.requires_grad = False
        else:
            # Fine-tune: freeze early layers, unfreeze later ones
            # For ResNet, let's unfreeze layer4 and above
            for name, param in self.resnet.named_parameters():
                if "layer4" in name or "fc" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.5), # Increased dropout
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)

class PretrainedEfficientNetB0(nn.Module):
    def __init__(self, num_classes=5, fine_tune=False):
        super(PretrainedEfficientNetB0, self).__init__()
        self.efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

        if not fine_tune:
            for param in self.efficientnet.parameters():
                param.requires_grad = False
        else:
            # Unfreeze later blocks (EfficientNet has features.0 to features.8)
            # Let's unfreeze from block 6 onwards
            for name, param in self.efficientnet.named_parameters():
                if any(x in name for x in ["features.6", "features.7", "features.8", "classifier"]):
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        num_ftrs = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier = nn.Sequential(
            nn.Dropout(0.5), # Increased dropout
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        return self.efficientnet(x)