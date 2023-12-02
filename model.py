import torch
import torch.nn as nn
from torchvision import models

class ChexNet(nn.Module):
    def __init__(self, num_classes=14, is_trained=True):
        super(ChexNet, self).__init__()
        self.densenet121 = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if is_trained else None)
        num_features = self.densenet121.classifier.in_features
        self.densenet121.classifier = nn.Sequential(
            nn.Linear(num_features, num_classes),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.densenet121(x)

    def load_weights(self, path):
        try:
            checkpoint = torch.load(path, map_location='cpu')
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    name = k[7:]
                else:
                    name = k
                new_state_dict[name] = v
            
            self.load_state_dict(new_state_dict)
            print(f"Weights loaded successfully from {path}")
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Running with random/ImageNet initialization.")
