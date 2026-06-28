BOARD_SIZE = 9
import torch
from torch import nn
from typing import Tuple

class AtariU_9x9_V0(nn.Module):
        def __init__(self, input_shape: int):
                super().__init__()
                self.conv_block = nn.Sequential(
                nn.Conv2d(in_channels=input_shape,
                        out_channels=256,
                        kernel_size=3,
                        stride=1,
                        padding=1),
                nn.BatchNorm2d(num_features=256),
                nn.ReLU()
                )
                self.partial_residual_blocks = nn.ModuleList(
                [nn.Sequential(
                        nn.Conv2d(in_channels=256,
                                out_channels=256,
                                kernel_size=3,
                                stride=1,
                                padding=1),
                        nn.BatchNorm2d(num_features=256),
                        nn.ReLU(),
                        nn.Conv2d(in_channels=256,
                                out_channels=256,
                                kernel_size=3,
                                stride=1,
                                padding=1),
                        nn.BatchNorm2d(num_features=256)
                ) for _ in range(1, 20, 1)]
                )
                self.policy_head = nn.Sequential(
                nn.Conv2d(in_channels=256,
                        out_channels=2,
                        kernel_size=1,
                        stride=1),
                nn.BatchNorm2d(num_features=2),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(in_features=2*BOARD_SIZE*BOARD_SIZE,
                        out_features=BOARD_SIZE*BOARD_SIZE + 1,
                        dtype=torch.float32)
                )

                self.value_head = nn.Sequential(
                nn.Conv2d(in_channels=256,
                        out_channels=1,
                        kernel_size=1,
                        stride=1),
                nn.BatchNorm2d(num_features=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(in_features=1*BOARD_SIZE*BOARD_SIZE,
                        out_features=256),
                nn.ReLU(),
                nn.Linear(in_features=256,
                        out_features=1),
                nn.Tanh()
                )

        def forward(self, x: torch.tensor) -> Tuple[torch.tensor, torch.tensor]:
                x = self.conv_block(x)
                for partial_residual_block in self.partial_residual_blocks:
                        x = partial_residual_block(x) + x
                        x = torch.relu(x)

                return (self.policy_head(x), self.value_head(x))
