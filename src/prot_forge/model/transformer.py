import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import nn

from .mlp import MLP


class MHA(nn.Module):
    """
    Multi-headed self-attention
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0

        self.qkv_f = nn.Linear(dim, dim * 3)
        self.fold_heads = Rearrange("b n (h d) -> (b h) n d", h=heads)
        self.heads = heads
        self.scale = (dim // heads) ** -0.5

        self.proj = nn.Linear(dim, dim)

        # raise NotImplementedError("Implement me in Question 3.3!")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: b n d
        Returns:
        - x: b n d
        """
        # 1. Project to Q, K, V and split into heads
        # We split the last dimension into 3 (Q,K,V) and then into num_heads
        qkv = self.qkv_f(x)
        # .chunk(3, dim=-1)
        # q, k, v = map(self.fold_heads, (q, k, v))
        q, k, v = rearrange(qkv, "b n (h d att) -> att b h n d", att=3, h=self.heads)

        # 2. Scaled Dot-Product Attention using einsum
        # b=batch, h=heads, i=target_seq, j=source_seq, d=head_dim
        dots = torch.einsum("b h i d, b h j d -> b h i j", q, k) * self.scale

        # if mask is not None:
        #     # Mask shape should be compatible with (batch, 1, 1, seq_len) or similar
        #     dots = dots.masked_fill(~mask, float('-inf'))

        attn = torch.softmax(dots, dim=-1)

        # 3. Apply attention weights to values
        out = torch.einsum("b h i j, b h j d -> b h i d", attn, v)

        # 4. Concatenate heads back to original d_model
        out = rearrange(out, "b h n d -> b n (h d)")

        return self.proj(out)


def modulate(x: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Args:
    - x: b n d
    - scale: b n d
    - bias: b n d
    Returns:
    - x: b n d
    """
    return x * (1 + scale) + bias


class DiffusionTransformerLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
    ):
        """
        Args:
        - n_tokens: sequence length (for sake of positional embeddings)
        - dim: dimension of hidden layers
        - heads: number of attention heads
        """
        super().__init__()

        # Initialize whatever you need here!
        self.mha = MHA(dim, heads)
        self.mlp = MLP([dim, dim * 4, dim])

        self.norm1 = nn.RMSNorm(dim, elementwise_affine=False)
        self.norm2 = nn.RMSNorm(dim, elementwise_affine=False)

        self.ada_ln = nn.Sequential(nn.RMSNorm(dim, elementwise_affine=False), nn.Linear(dim, dim * 6))

        # Initialize conditioning to zero - stabilizes residual connection!
        nn.init.zeros_(self.ada_ln[1].weight)
        nn.init.zeros_(self.ada_ln[1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: b n d
        - c: b d
        Returns:
        - x: b n d
        """
        # 1. Compute conditioning gating, scaling, and bias
        c = rearrange(self.ada_ln(c), "b d -> b 1 d")  # b 1 d
        attn_scale, attn_bias, attn_gate, ff_scale, ff_bias, ff_gate = c.chunk(6, dim=-1)

        # 2. Attention + FF
        x = x + attn_gate * self.mha(modulate(self.norm1(x), attn_scale, attn_bias))
        x = x + ff_gate * self.mlp(modulate(self.norm2(x), ff_scale, ff_bias))

        return x
        # raise NotImplementedError("Implement me in Question 3.3!")


class DiffusionTransformer(nn.Module):
    def __init__(
        self,
        depth: int,
        n_tokens: int,
        dim: int,
        **layer_kwargs,
    ):
        """
        Args:
        - n_tokens: sequence length (for sake of positional embeddings)
        - dim: dimension of hidden layers
        - heads: number of attention heads
        - depth: number of layers
        """
        super().__init__()

        # Initialize DiT layers + positional encodings
        # raise NotImplementedError("Implement me in Question 3.3!")
        self.positional_encoding = nn.Parameter(torch.randn(n_tokens, dim))

        self.layers = nn.ModuleList([DiffusionTransformerLayer(dim=dim, **layer_kwargs) for _ in range(depth)])

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: b n d
        - c: b d
        Returns:
        - x: b n d
        """
        # 1. Add encodings to x
        x = x + self.positional_encoding.unsqueeze(0)  # b n d

        # 2. Pass through DiT layers
        for layer in self.layers:
            x = layer(x, c)

        return x
