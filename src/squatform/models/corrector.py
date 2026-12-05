import torch
from torch import nn

from squatform.models.classifier import JointEmbedding, GraphConv
from squatform.skeleton import NUM_KEYPOINTS, NUM_ERRORS


class ResidualMLPCorrector(nn.Module):
    def __init__(self, hidden=512, num_layers=4):
        super().__init__()
        layers = []
        previous = NUM_KEYPOINTS * 3 + NUM_ERRORS
        for _ in range(num_layers):
            layers += [nn.Linear(previous, hidden), nn.ReLU()]
            previous = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, NUM_KEYPOINTS * 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, keypoints, errors):
        features = torch.cat([keypoints.flatten(1), errors], dim=1)
        return self.head(self.body(features)).view(-1, NUM_KEYPOINTS, 2)


class ResidualGCNCorrector(nn.Module):
    def __init__(self, channels=(64, 128, 128, 64), embedding_dim=16):
        super().__init__()
        layers = [JointEmbedding(embedding_dim)]
        previous = 3 + NUM_ERRORS + embedding_dim
        for width in channels:
            layers += [GraphConv(previous, width), nn.LayerNorm(width), nn.ReLU()]
            previous = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(previous, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, keypoints, errors):
        per_joint_errors = errors[:, None, :].expand(-1, keypoints.shape[1], -1)
        return self.head(self.body(torch.cat([keypoints, per_joint_errors], dim=-1)))


def build_corrector(name):
    if name == "mlp":
        return ResidualMLPCorrector()
    if name == "gcn":
        return ResidualGCNCorrector()
    raise ValueError()
