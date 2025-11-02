import hashlib
import torch
import torch.nn as nn

data = "secure_ml"
hashed = hashlib.sha256(data.encode()).hexdigest()

class CryptoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(32, 32)

    def forward(self, x):
        return torch.sigmoid(self.layer(x))

print("SHA256:", hashed)
