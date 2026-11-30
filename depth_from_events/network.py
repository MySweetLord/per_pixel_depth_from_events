import torch.nn as nn
import torch.nn.functional as F

from depth_from_events.blocks import minGRU
from depth_from_events.network_utils import NetworkWrapper


class DepthPoseNetwork(nn.Module):

    def __init__(self, input_dim, hidden_dim, scaling=(1., 1.)):
        super().__init__()

        self.scaling = scaling

        self.memory = minGRU(
            dim              = input_dim,
            expansion_factor = hidden_dim / input_dim,
        )

        self.depth_head = nn.Linear(hidden_dim, 1)
        self.pose_head  = nn.Linear(hidden_dim, 6)


    def forward(self, x_t, prev_hidden=None):

        hidden = self.memory(x_t, prev_hidden)

        #TODO temporary sparse output of pose estimation

        depth = F.softplus(self.depth_head(hidden))         # Haagenars uses sofplus for depth and sigmoid for disparity
        pose  = self.pose_head(hidden)                      # Haagenares uses identity if "pose" else sigmoid

        depth_scale, pose_scale = self.scaling

        next_hidden = hidden[:, -1:]                        # out = [h1, h2, ..., hT] and next_h = hT

        return (depth * depth_scale, pose * pose_scale), next_hidden


class WrappedDepthPoseNetwork(NetworkWrapper, DepthPoseNetwork):
    pass