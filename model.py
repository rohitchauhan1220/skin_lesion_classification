import torch.nn as nn
from torchvision import models


class SkinCancerModel(nn.Module):

    def __init__(self):
        super(SkinCancerModel, self).__init__()

        # Load pretrained ResNet18
        self.model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        # Freeze feature extraction layers
        for param in self.model.parameters():
            param.requires_grad = False

        # Replace final layer
        self.model.fc = nn.Sequential(
            nn.Linear(self.model.fc.in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        return self.model(x)
