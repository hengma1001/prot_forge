import torch
from torch import nn

from prot_forge.vector_field import ConditionalVectorField

from .encoder import FourierEncoder
from .patchify import Depatchifier, Patchifier
from .transformer import DiffusionTransformer


class MNISTDiffusionTransformer(ConditionalVectorField):
    def __init__(
        self,
        patch_size: int = 8,
        num_layers: int = 12,
        dim: int = 256,
        heads: int = 4,
    ):
        super().__init__()
        # 0. Construct time_embedder and y_embedder
        self.time_embedder = FourierEncoder(dim=dim)
        self.y_embedder = nn.Embedding(11, dim)

        # 1. Construct patchifier
        self.patchifier = Patchifier(img_size=32, patch_size=patch_size, dim=dim)

        # 2. Construct DiT
        self.dit = DiffusionTransformer(
            depth=num_layers,
            n_tokens=(32 // patch_size) ** 2,
            dim=dim,
            heads=heads,
        )

        # 3. Construct de-patchifier
        self.depatchifier = Depatchifier(
            img_size=32,
            patch_size=patch_size,
            dim=dim,
        )

        # raise NotImplementedError("Implement me in Question 3.5!")

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: b 1 32 32
        - t: b 1 1 1
        - c: b 1 1 1
        Returns:
        - u_t^theta(x|y): b 1 32 32
        """
        # 1. Embed time and y
        t = self.time_embedder(t)  # b dim
        y = self.y_embedder(y)  # b dim

        # 2. Patchify
        x = self.patchifier(x)  # b n dim

        # 3. Pass through DiT
        x = self.dit(x, y)  # b n dim

        # 4. Depatchify
        x = self.depatchifier(x)  # b 1 32 32

        return x
