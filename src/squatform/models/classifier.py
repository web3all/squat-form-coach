import torch
from torch import nn

from squatform.rules import RuleClassifier
from squatform.skeleton import BONE_INDICES, NUM_KEYPOINTS

def normalized_adjacency(num_keypoints=NUM_KEYPOINTS):
    adjacency = torch.eye(num_keypoints)
    for parent, child in BONE_INDICES:
        adjacency[parent, child] = adjacency[parent, child] = 1
    inverse_sqrt_degree = adjacency.sum(dim=1).rsqrt()
    return inverse_sqrt_degree[:, None] * adjacency * inverse_sqrt_degree[None, :]


class GraphConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.self_linear = nn.Linear(in_channels, out_channels)
        self.neighbor_linear = nn.Linear(in_channels, out_channels, bias=False)
        neighbor_adjacency = normalized_adjacency()
        neighbor_adjacency.fill_diagonal_(0)
        self.register_buffer("neighbor_adjacency", neighbor_adjacency)

    def forward(self, joint_features):
        neighbor_messages = torch.einsum("jk,bkc->bjc", self.neighbor_adjacency, self.neighbor_linear(joint_features))
        return self.self_linear(joint_features) + neighbor_messages


class KeypointMLP(nn.Module):
    def __init__(self, num_outputs, hidden=256, dropout=0.2, in_channels=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(NUM_KEYPOINTS * in_channels, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_outputs),
        )

    def forward(self, x):
        return self.network(x)


class JointEmbedding(nn.Module):
    def __int__(self, embedding_dim=16):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(NUM_KEYPOINTS, embedding_dim) * 0.1)

    def forward(self, x):
        return torch.cat([x, self.embedding.expand(x.shape[0])], dim=-1)


class SkeletonGCN(nn.Module):
    def __init__(self, num_outputs, channels=(64, 128, 128), dropout=0.2, in_channels=3, embedding_dim=16):
        super().__init__()
        layers = [JointEmbedding(embedding_dim)]
        previous = in_channels + embedding_dim
        for width in channels:
            layers += [GraphConv(previous, width), nn.LayerNorm(width), nn.ReLU(), nn.Dropout(dropout)]
            previous = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(previous * NUM_KEYPOINTS, num_outputs)

    def forward(self, x):
        return self.head(self.body(x).flatten(1))


def build_classifier(name, num_outputs):
    if name == "mlp":
        return KeypointMLP(num_outputs)
    if name == "gcn":
        return SkeletonGCN(num_outputs)
    if name == "rules":
        return RuleClassifier(num_outputs)
    raise ValueError()
