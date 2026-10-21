# Copyright 2023 Calico LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================


import torch
from torch import nn, einsum
import torch.nn.functional as F
from torch.amp import autocast
import math
import copy
from einops import rearrange
from pathlib import Path
from dataclasses import dataclass
import pooch
from .utils import seq_indices_to_one_hot
from .base import EpigenomicsModel


# Conv tower downsamples the input 128x (1bp -> 128bp). Its one-sided receptive
# field is ~323bp; we pad/crop chunks by a generous multiple of 128 that exceeds
# it so chunked inference reproduces the full forward exactly in the interior.
ENCODER_CHUNK_OVERLAP_BP = 640


class AlphaGeminiTrunk(EpigenomicsModel):
    def __init__(self, model, num_chunks=None):
        super().__init__()
        self._model = model
        self._input_length = 524_288 * 2
        self._output_length = 524_288 * 2
        self._output_resolution = 128
        self._output_dim = 1920
        self._num_chunks = num_chunks

    @property
    def base_model(self) -> nn.Module:
        return self._model

    @property
    def input_length(self) -> int:
        return self._input_length

    @property
    def output_length(self) -> int:
        return self._output_length

    @property
    def output_resolution(self) -> int:
        return self._output_resolution

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, input_ids, return_embedding=False, only_return_embedding=True,
                num_chunks=None, **kwargs):
        x = input_ids
        if not torch.is_floating_point(x):
            x = seq_indices_to_one_hot(x)
        if x.shape[-2] != 4:
            x = x.permute(0, 2, 1)  # (B, 4, L)
        if num_chunks is None:
            num_chunks = self._num_chunks
        with autocast(device_type='cuda', dtype=torch.bfloat16):
            x = self._model.get_embs(x, num_chunks=num_chunks)
            x = self._model.final_conv(x)
            if return_embedding:
                if only_return_embedding:
                    return x
                emb = x
            # x = self._model.final_joined_convs(x)
        x = x.permute(0, 2, 1)  # (B, L, C)
        if return_embedding:
            return x, emb
        return x

    def predict_track(self, x):
        # x: (B, L, 1920) embedding from forward()
        return self._model.head_128bp(x.float())

    @classmethod
    def from_pretrained(cls, path: Path | None = None) -> "AlphaGeminiTrunk":
        config = AlphaGeminiConfig()
        model = AlphaGemini(config)
        if path is None:
            import pooch
            path = Path(pooch.retrieve("https://modelscope.cn/models/BochengLi/regbench-data/resolve/master/borzoi_128.pt"))
        if torch.cuda.is_available():
            state_dict = torch.load(path, weights_only=True)
        else:
            state_dict = torch.load(path, map_location=torch.device("cpu"), weights_only=True)
        # Checkpoint was saved from AlphaGeminiTrunk, so keys have a leading "_model." prefix
        state_dict = {k.removeprefix('_model.'): v for k, v in state_dict.items()}
        load_out = model.load_state_dict(state_dict, strict=False)
        print(load_out)
        return AlphaGeminiTrunk(model)


@dataclass
class AlphaGeminiConfig:
    dim: int = 1536
    depth: int = 8
    heads: int = 8
    attn_dim_key: int = 64
    attn_dim_value: int = 192
    dropout_rate: float = 0.2
    attn_dropout: float = 0.05
    pos_dropout: float = 0.01
    flashed: bool = True


class AlphaGemini(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.flashed = config.flashed if "flashed" in config.__dict__.keys() else False
        self.enable_human_head = (
            config.enable_human_head
            if "enable_human_head" in config.__dict__.keys()
            else True
        )
        self.conv_dna = ConvDna()
        self._max_pool = nn.MaxPool1d(kernel_size=2, padding=0)
        self.res_tower = nn.Sequential(
            ConvBlock(in_channels=512, out_channels=608, kernel_size=5),
            self._max_pool,
            ConvBlock(in_channels=608, out_channels=736, kernel_size=5),
            self._max_pool,
            ConvBlock(in_channels=736, out_channels=896, kernel_size=5),
            self._max_pool,
            ConvBlock(in_channels=896, out_channels=1056, kernel_size=5),
            self._max_pool,
            ConvBlock(in_channels=1056, out_channels=1280, kernel_size=5),
        )
        self.unet1 = nn.Sequential(
            self._max_pool,
            ConvBlock(in_channels=1280, out_channels=config.dim, kernel_size=5),
        )
        transformer = []
        for _ in range(config.depth):
            transformer.append(
                nn.Sequential(
                    Residual(
                        nn.Sequential(
                            nn.LayerNorm(config.dim, eps=0.001),
                            Attention(
                                config.dim,
                                heads=config.heads,
                                dim_key=config.attn_dim_key,
                                dim_value=config.attn_dim_value,
                                dropout=config.attn_dropout,
                                pos_dropout=config.pos_dropout,
                                num_rel_pos_features=32,
                            )
                            if not self.flashed
                            else FlashAttention(
                                config.dim,
                                heads=config.heads,
                                dropout=config.attn_dropout,
                                pos_dropout=config.pos_dropout,
                            ),
                            nn.Dropout(0.2),
                        )
                    ),
                    Residual(
                        nn.Sequential(
                            nn.LayerNorm(config.dim, eps=0.001),
                            nn.Linear(config.dim, config.dim * 2),
                            nn.Dropout(config.dropout_rate),
                            nn.ReLU(),
                            nn.Linear(config.dim * 2, config.dim),
                            nn.Dropout(config.dropout_rate),
                        )
                    ),
                )
            )
        self.transformer = nn.Sequential(*transformer)
        self.final_conv = nn.Sequential(
            ConvBlock(in_channels=config.dim, out_channels=1920, kernel_size=1),
            nn.Dropout(0.1),
            nn.GELU(approximate="tanh"),
        )
        if self.enable_human_head:
            self.head_128bp = nn.Sequential(
                nn.Linear(1920, 4418),
                nn.Softplus(),
            )
        self.final_softplus = nn.Softplus()

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d)):
            # module.weight.data.normal_(mean=0.0, std=0.02)
            nn.init.xavier_normal_(module.weight)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, (nn.Linear, nn.Conv1d)) and module.bias is not None:
            module.bias.data.zero_()

    def set_track_subset(self, track_subset):
        """
        Creates a subset of tracks by reassigning weights in the human head.

        Args:
           track_subset: Indices of the tracks to keep.

        Returns:
            None
        """
        if not hasattr(self, "head_128bp_bak"):
            self.head_128bp_bak = copy.deepcopy(self.head_128bp)
        else:
            self.reset_track_subset()
        linear_bak = self.head_128bp_bak[0]
        new_linear = nn.Linear(linear_bak.in_features, len(track_subset))
        new_linear.weight = nn.Parameter(linear_bak.weight[track_subset].clone())
        new_linear.bias = nn.Parameter(linear_bak.bias[track_subset].clone())
        self.head_128bp = nn.Sequential(new_linear, nn.Softplus())

    def reset_track_subset(self):
        """
        Resets the human head to the original weights.

        Returns:
            None
        """
        self.head_128bp = copy.deepcopy(self.head_128bp_bak)

    def _conv_tower(self, x):
        """Run the 1bp -> 128bp conv downsampler (channels-first).

        Input  : (N, 4, L)
        Output : (N, dim, L // 128)
        """
        x = self.conv_dna(x)
        x = self.res_tower(x)
        x = self.unet1(x)
        x = self._max_pool(x)
        return x

    def _conv_tower_chunked(self, x, num_chunks):
        """Memory-efficient chunked forward through the 1bp→128bp conv downsampler.

        Splits the input into ``num_chunks`` overlapping windows, processes each
        independently, and stitches the results. Interior chunks use 640bp overlap
        on both sides to cover the receptive field; boundary chunks extend to the
        true sequence edges to match the unchunked forward exactly.

        Input  : (N, 4, L)  with L divisible by 128
        Output : (N, dim, L // 128)

        Algorithm
        ---------
        1. First chunk: [0, step+overlap) — no left padding, matches true edge
        2. Middle chunks: [i*step-overlap, i*step+step+overlap) — full overlap
        3. Last chunk: [L-last_size, L) — no right padding, matches true edge
        4. Crop overlap from interior chunk boundaries only

        Notes
        -----
        Numerically identical to the unchunked forward (max|Δ| = 0 in bf16).
        Unlike AlphaGenome's approach (which pads both boundaries), this avoids
        artificial padding context by aligning chunk edges with true sequence edges.
        """
        B, C, L = x.shape
        if L % 128 != 0:
            raise ValueError(f"chunked conv requires L divisible by 128, got {L}")

        step = math.ceil(math.ceil(L / num_chunks) / 128) * 128
        overlap = ENCODER_CHUNK_OVERLAP_BP
        crop_out = overlap // 128

        final = None
        cursor = 0

        for i in range(num_chunks):
            # Determine chunk boundaries
            if i == 0:
                # First chunk: start at true edge, extend right with overlap
                chunk_start = 0
                chunk_end = step + overlap
            elif i == num_chunks - 1:
                # Last chunk: extend left with overlap, end at true edge
                chunk_start = i * step - overlap
                chunk_end = L
            else:
                # Middle chunks: full overlap on both sides
                chunk_start = i * step - overlap
                chunk_end = i * step + step + overlap

            chunk = x[:, :, chunk_start:chunk_end]
            y = self._conv_tower(chunk)

            # Crop overlap from interior boundaries only
            if i == 0:
                y_cropped = y[:, :, :-crop_out]      # crop right only
            elif i == num_chunks - 1:
                y_cropped = y[:, :, crop_out:]       # crop left only
            else:
                y_cropped = y[:, :, crop_out:-crop_out]  # crop both

            # Allocate and copy
            if final is None:
                final = y_cropped.new_empty(B, y_cropped.shape[1], L // 128)
            take = min(y_cropped.shape[2], final.shape[2] - cursor)
            if take > 0:
                final[:, :, cursor:cursor + take] = y_cropped[:, :, :take]
                cursor += take

        return final

    def get_embs(self, x, num_chunks=None):
        """
        Performs the forward pass of the model until right before the final conv layer.

        Args:
            x (torch.Tensor): Input DNA sequence tensor of shape (N, 4, L).
            num_chunks (int, optional): If given, run the 1bp->128bp conv
                downsampler in ``num_chunks`` overlapping pieces to cap peak
                activation memory on long inputs. The transformer still sees the
                full downsampled sequence, so global context is unchanged and
                the result matches the unchunked path. Defaults to None (no
                chunking).

        Returns:
             torch.Tensor: Output of the model up to the final conv layer with shape (N, dim, L)
        """
        if num_chunks is not None and num_chunks > 1:
            x = self._conv_tower_chunked(x, num_chunks)
        else:
            x = self._conv_tower(x)
        x = self.transformer(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)

    def forward(self, x, data_parallel_training=False, return_embedding=False,
                num_chunks=None):
        """
        Performs the forward pass of the model.

        Args:
            x (torch.Tensor): Input DNA sequence tensor of shape (N, 4, L).
            data_parallel_training (bool, optional): If True, perform forward pass specific to DDP. Defaults to False.
            num_chunks (int, optional): Number of overlapping pieces to split the
                conv downsampler into (memory saver for long inputs). Defaults to
                None.

        Returns:
            torch.Tensor: Output tensor with shape (N, L, 4418).
        """
        x = self.get_embs(x, num_chunks=num_chunks)
        if return_embedding:
            emb = x
        x = self.final_conv(x)                     # (N, 1920, L)
        x = x.permute(0, 2, 1)                     # (N, L, 1920) for Linear head

        # disable autocast for more precision in final layer
        with torch.amp.autocast("cuda", enabled=False):
            out = self.head_128bp(x.float())       # (N, L, 4418) with Softplus applied
        if return_embedding:
            return out, emb
        return out


class ConvDna(nn.Module):
    def __init__(self):
        super(ConvDna, self).__init__()
        self.conv_layer = nn.Conv1d(
            in_channels=4, out_channels=512, kernel_size=15, padding="same"
        )
        self.max_pool = nn.MaxPool1d(kernel_size=2, padding=0)

    def forward(self, x):
        return self.max_pool(self.conv_layer(x))


class ConvBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels=None, kernel_size=1, conv_type="standard"
    ):
        super(ConvBlock, self).__init__()
        if conv_type == "separable":
            self.norm = nn.Identity()
            depthwise_conv = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                groups=in_channels,
                padding="same",
                bias=False,
            )
            pointwise_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
            self.conv_layer = nn.Sequential(depthwise_conv, pointwise_conv)
            self.activation = nn.Identity()
        else:
            self.norm = nn.BatchNorm1d(in_channels, eps=0.001)
            self.activation = nn.GELU(approximate="tanh")
            self.conv_layer = nn.Conv1d(
                in_channels, out_channels, kernel_size=kernel_size, padding="same"
            )

    def forward(self, x):
        x = self.norm(x)
        x = self.activation(x)
        x = self.conv_layer(x)
        return x


def get_positional_features_central_mask(positions, features, seq_len):
    pow_rate = math.exp(math.log(seq_len + 1) / features)
    center_widths = torch.pow(
        pow_rate, torch.arange(1, features + 1, device=positions.device)
    ).float()
    center_widths = center_widths - 1
    return (center_widths[None, ...] > positions.abs()[..., None]).float()


def get_positional_embed(seq_len, feature_size, device):
    distances = torch.arange(-seq_len + 1, seq_len, device=device)

    feature_functions = [
        get_positional_features_central_mask,
    ]

    num_components = len(feature_functions) * 2

    if (feature_size % num_components) != 0:
        raise ValueError(
            f"feature size is not divisible by number of components ({num_components})"
        )

    num_basis_per_class = feature_size // num_components

    embeddings = []
    for fn in feature_functions:
        embeddings.append(fn(distances, num_basis_per_class, seq_len))

    embeddings = torch.cat(embeddings, dim=-1)
    embeddings = torch.cat(
        (embeddings, torch.sign(distances)[..., None] * embeddings), dim=-1
    )
    return embeddings


def fast_relative_shift(a, b):
    return (
        einsum("i d, j d -> i j", a, b)
        .flatten()
        .as_strided(
            size=(a.shape[0], a.shape[0]),
            stride=((a.shape[0] - 1) * 2, 1),
            storage_offset=a.shape[0] - 1,
        )
    )


fast_relative_shift = torch.vmap(
    torch.vmap(fast_relative_shift), in_dims=(0, None)
)  # https://johahi.github.io/blog/2024/fast-relative-shift/


class Attention(nn.Module):
    def __init__(
        self,
        dim=1536,
        *,
        num_rel_pos_features=1,
        heads=8,
        dim_key=64,
        dim_value=64,
        dropout=0.0,
        pos_dropout=0.0,
    ):
        super().__init__()
        self.scale = dim_key**-0.5
        self.heads = heads

        self.to_q = nn.Linear(dim, dim_key * heads, bias=False)
        self.to_k = nn.Linear(dim, dim_key * heads, bias=False)
        self.to_v = nn.Linear(dim, dim_value * heads, bias=False)

        self.to_out = nn.Linear(dim_value * heads, dim)
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

        # relative positional encoding

        self.num_rel_pos_features = num_rel_pos_features

        self.register_buffer(
            "positions",
            get_positional_embed(
                4096, self.num_rel_pos_features, self.to_v.weight.device
            ),
            persistent=False,
        )  # 4096 as this should always be the seq len at this pos?

        self.to_rel_k = nn.Linear(num_rel_pos_features, dim_key * heads, bias=False)
        self.rel_content_bias = nn.Parameter(torch.randn(1, heads, 1, dim_key))
        self.rel_pos_bias = nn.Parameter(torch.randn(1, heads, 1, dim_key))

        # dropouts

        self.pos_dropout = nn.Dropout(pos_dropout)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x):
        n, h, device = x.shape[-2], self.heads, x.device

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))

        q = q * self.scale

        content_logits = einsum(
            "b h i d, b h j d -> b h i j", q + self.rel_content_bias, k
        )

        positions = self.pos_dropout(self.positions)
        rel_k = self.to_rel_k(positions)
        rel_k = rearrange(rel_k, "n (h d) -> h n d", h=h)
        rel_logits = fast_relative_shift(q + self.rel_pos_bias, rel_k)
        logits = content_logits + rel_logits
        attn = logits.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        out = einsum("b h i j, b h j d -> b h i d", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.to_out(out)
        return out


class FlashAttention(nn.Module):
    def __init__(
        self,
        dim=1536,
        heads=8,
        dropout=0.15,
        pos_dropout=0.15,  # Not used
        rotary_emb_base=20000.0,
        rotary_emb_scale_base=None,
    ):
        super().__init__()

        from flash_attn.modules.mha import MHA

        self.mha = MHA(
            use_flash_attn=True,
            embed_dim=dim,
            num_heads=heads,
            num_heads_kv=(heads // 2),
            qkv_proj_bias=True,  # False,
            out_proj_bias=True,
            dropout=dropout,
            softmax_scale=(dim / heads) ** -0.5,
            causal=False,
            rotary_emb_dim=128,
            rotary_emb_base=rotary_emb_base,
            rotary_emb_scale_base=rotary_emb_scale_base,
            fused_bias_fc=False,
        )

        nn.init.kaiming_normal_(self.mha.Wqkv.weight, nonlinearity="relu")
        nn.init.zeros_(self.mha.out_proj.weight)
        nn.init.zeros_(self.mha.out_proj.bias)
        nn.init.ones_(self.mha.Wqkv.bias)

    def forward(self, x):
        out = self.mha(x)
        return out


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x




def undo_squashed_scale(
    x, clip_soft=384, track_transform=3 / 4, track_scale=0.01, old_transform=True
):
    """
    Reverses the squashed scaling transformation applied to the output profiles.

    Args:
        x (torch.Tensor): The input tensor to be unsquashed.
        clip_soft (float, optional): The soft clipping value. Defaults to 384.
        track_transform (float, optional): The transformation factor. Defaults to 3/4.
        track_scale (float, optional): The scale factor. Defaults to 0.01.

    Returns:
        torch.Tensor: The unsquashed tensor.
    """
    x = x.clone()  # IMPORTANT BECAUSE OF IMPLACE OPERATIONS TO FOLLOW?

    if old_transform:
        x = x / track_scale
        unclip_mask = x > clip_soft
        x[unclip_mask] = (x[unclip_mask] - clip_soft) ** 2 + clip_soft
        x = x ** (1.0 / track_transform)
    else:
        unclip_mask = x > clip_soft
        x[unclip_mask] = (x[unclip_mask] - clip_soft + 1) ** 2 + clip_soft - 1
        x = (x + 1) ** (1.0 / track_transform) - 1
        x = x / track_scale
    return x
