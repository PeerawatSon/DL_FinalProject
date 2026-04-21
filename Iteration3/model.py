import torch
import torch.nn as nn
import torchvision.models as models

class PretrainedConvNeXtTiny(nn.Module):
    def __init__(self, num_classes=5, fine_tune=True):
        super(PretrainedConvNeXtTiny, self).__init__()
        self.convnext = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)

        if not fine_tune:
            for param in self.convnext.parameters():
                param.requires_grad = False
        else:
            # Fine-tune: unfreeze later blocks
            # ConvNeXt has features[0] to features[7]
            # Let's unfreeze from block 6 onwards
            for name, param in self.convnext.named_parameters():
                if any(x in name for x in ["features.6", "features.7", "classifier"]):
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        num_ftrs = self.convnext.classifier[2].in_features
        self.convnext.classifier[2] = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        return self.convnext(x)

class PretrainedEfficientNetV2S(nn.Module):
    def __init__(self, num_classes=5, fine_tune=True):
        super(PretrainedEfficientNetV2S, self).__init__()
        self.efficientnet = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)

        if not fine_tune:
            for param in self.efficientnet.parameters():
                param.requires_grad = False
        else:
            # Unfreeze later stages
            for name, param in self.efficientnet.named_parameters():
                if any(x in name for x in ["features.6", "features.7", "classifier"]):
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        num_ftrs = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier[1] = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        return self.efficientnet(x)

class PretrainedViT_B_16(nn.Module):
    def __init__(self, num_classes=5, fine_tune=True):
        super(PretrainedViT_B_16, self).__init__()
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)

        if not fine_tune:
            for param in self.vit.parameters():
                param.requires_grad = False
        else:
            # Unfreeze last few encoder layers and the head
            # ViT has encoder.layers[0] to encoder.layers[11]
            for name, param in self.vit.named_parameters():
                if any(x in name for x in ["encoder.layers.10", "encoder.layers.11", "heads"]):
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        num_ftrs = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        return self.vit(x)
