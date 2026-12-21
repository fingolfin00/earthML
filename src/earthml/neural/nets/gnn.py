import torch
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from earthml.logging import get_logger
from earthml.neural.module import EarthMLLightningModule

logger = get_logger(__name__)


class GCN(EarthMLLightningModule):
    def __init__(self):
        super().__init__()
        logger.debug("Initializing GCN")
        self.conv1 = GCNConv(3, 4)  # First layer: 3 input features, 4 output features
        self.conv2 = GCNConv(4, 2)  # Second layer: 4 input features, 2 output features

    def forward(self, data: Data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        return self.conv2(x, edge_index)
