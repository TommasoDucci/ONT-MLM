import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable
from functools import partial

############Sequence Encoder##############
class Stem(nn.Module):
    def __init__(self, token_space_dim: int, embed_dim : int):
        super().__init__()
        self.conv = nn.Conv1d(token_space_dim, embed_dim, kernel_size=15, stride = 1, padding="same")
        self.act  = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)      # (B, L, C) → (B, C, L)
        x = self.act(self.conv(x))
        return x.transpose(1, 2)   # (B, C, L) → (B, L, C)

class ConvBlock(nn.Module):
    def __init__(self, embed_dim: int, size : int = 5):
        super().__init__()
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.conv       = nn.Conv1d(embed_dim, embed_dim, kernel_size=size, padding="same")
        self.act        = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)     # (B, L, C)
        x = x.transpose(1, 2)      # (B, C, L)
        x = self.act(self.conv(x))
        return x.transpose(1, 2)   # (B, L, C)

class ResidualDownsampleBlock(nn.Module):
    def __init__(self,embed_dim):
        super().__init__()
        self.conv = ConvBlock(embed_dim,size = 5)
        self.projector = ConvBlock(embed_dim,size = 1)
        self.pool = nn.AvgPool1d(kernel_size=2, stride = 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x + self.projector(x)
        x = self.pool(x.transpose(1, 2)).transpose(1, 2)   # (B, L, C) → (B, C, L) → pool → (B, L//2, C)
        return x

class SequenceEncoder(nn.Module):
    def __init__(self,embed_dim : int, num_downsamples : int, residuals : list | None = None):
        super().__init__()
        self.layers = nn.ModuleList([ResidualDownsampleBlock(embed_dim) for _ in range(num_downsamples)])
        self.residuals = residuals if residuals is not None else [0] * num_downsamples

    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        for i,layer in enumerate(self.layers):
            self.residuals[i] = x
            x = layer(x)
        return x   

############RoPE##############
def RoPE(q: torch.Tensor, k: torch.Tensor, base_freq: int) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (B, H, L, D)
    L, D = q.shape[2], q.shape[-1]
    half = D // 2

    inv_freq = 1.0 / (base_freq ** (torch.arange(0, D, 2, device=q.device).float() / D))   # (half,)
    freqs    = torch.outer(torch.arange(L, device=q.device).float(), inv_freq)              # (L, half)
    cos, sin = freqs.cos(), freqs.sin()
    cos = cos.unsqueeze(0).unsqueeze(0)   # (1, 1, L, half) — broadcast su B, H
    sin = sin.unsqueeze(0).unsqueeze(0)

    def rotate(x):
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin,
                           x2 * cos + x1 * sin], dim=-1)

    return rotate(q), rotate(k)

############Transformer Tower##############
class MultiHeadAttention(nn.Module):
    def __init__(self,embed_dim : int,key_size : int, n_heads : int,embed_func : Callable | None = None):
        super().__init__()
        self.embed_func = embed_func

        self.wq = nn.Linear(embed_dim,key_size * n_heads)
        self.wk = nn.Linear(embed_dim,key_size * n_heads)
        self.wv = nn.Linear(embed_dim,key_size * n_heads)
        self.proj = nn.Linear(key_size * n_heads, embed_dim)
        
        self.n_heads = n_heads
        self.key_size = key_size

    def forward(self,x : torch.Tensor,attn_mask : torch.Tensor | None = None) -> torch.Tensor :
        B, L, _ = x.shape
        H, D    = self.n_heads, self.key_size

        q = self.wq(x).view(B, L, H, D).transpose(1, 2)   # (B, H, L, D)
        k = self.wk(x).view(B, L, H, D).transpose(1, 2)
        v = self.wv(x).view(B, L, H, D).transpose(1, 2)

        if self.embed_func is not None:
            q,k = self.embed_func(q,k)

        if attn_mask is not None:
            attn_mask = attn_mask.to(q.dtype).masked_fill(attn_mask == 0, float('-inf')).masked_fill(attn_mask == 1, 0.0)

        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)   # (B, H, L, D)
        x = x.transpose(1, 2).reshape(B, L, H * D)    # (B, L, H*D)
        x = self.proj(x)

        return x

class FFNBlock(nn.Module):
    def __init__(self, embed_dim: int, ffn_embed_dim: int):
        super().__init__()
        self.proj1 = nn.Linear(embed_dim, 2 * ffn_embed_dim)
        self.proj2 = nn.Linear(ffn_embed_dim, embed_dim)
        self.act   = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.proj1(x).chunk(2, dim=-1)   
        x = self.act(x1) * x2                     
        return self.proj2(x)

class TransformerBlock(nn.Module):
    def __init__(self,embed_dim : int,key_size : int, n_heads : int, ffn_embed_dim: int, 
                 embed_func : Callable | None = None):
        super().__init__()
        self.pre_layer_norm = nn.LayerNorm(embed_dim)
        self.mha = MultiHeadAttention(embed_dim,key_size,n_heads,embed_func)
        self.ffn = FFNBlock(embed_dim,ffn_embed_dim)
        self.post_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self,x : torch.Tensor, attn_mask : torch.Tensor | None = None) -> torch.Tensor :
        x = self.pre_layer_norm(x)
        x = x + self.mha(x, attn_mask)
        x = self.post_layer_norm(x)
        x = x + self.ffn(x)
        return x

class TransformerTower(nn.Module):
    def __init__(self,n_stacks, embed_dim : int,key_size : int, n_heads : int, ffn_embed_dim: int, 
                 embed_func : Callable | None = None):
        super().__init__()
        self.layers = nn.ModuleList([TransformerBlock(embed_dim,key_size,n_heads,ffn_embed_dim,embed_func) 
                                     for _ in range(n_stacks)])


    def forward(self, x : torch.Tensor, attn_mask : torch.Tensor | None = None) -> torch.Tensor :
        for layer in self.layers:
            x = layer(x, attn_mask)
        return x

############Sequence Decoder##############
class DeconvBlock(nn.Module):
    def __init__(self,embed_dim: int, kernel_size: int = 5, upsample: bool = True):
        super().__init__()
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.conv       = nn.ConvTranspose1d(
            embed_dim, embed_dim, kernel_size,
            stride=2 if upsample else 1,
            padding=kernel_size // 2 if upsample else 0,
            output_padding=1 if upsample else 0,
        )
        self.act        = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        x = x.transpose(1, 2)      # (B, L, C) → (B, C, L)
        x = self.act(self.conv(x))
        return x.transpose(1, 2)   # (B, C, L) → (B, L, C)

class ResidualUpsampleBlock(nn.Module):
    def __init__(self,embed_dim):
        super().__init__()
        self.deconv = DeconvBlock(embed_dim, kernel_size=5, upsample=True)
        self.skip = DeconvBlock(embed_dim, kernel_size=1, upsample=False)

    def forward(self, x : torch.Tensor) -> torch.Tensor :
        x = self.deconv(x)
        x = x + self.skip(x)
        return x

class SequenceDecoder(nn.Module):
    def __init__(self,embed_dim : int, n_upsample : int, residuals : list):
        super().__init__()
        assert len(residuals) == n_upsample
        self.layers = nn.ModuleList([ResidualUpsampleBlock(embed_dim) for _ in range(n_upsample)])
        self.residuals = residuals

    def forward(self,x):
        for i,layer in enumerate(self.layers):
            x = layer(x) + self.residuals[-i-1]
        return x
############LM_head##############
class Lm_head(nn.Sequential):
    def __init__(self, embed_dim : int, token_space_dim : int):
        super().__init__(nn.GELU(), nn.Linear(embed_dim,token_space_dim))

############NTv3 ipse##############
class NucleotideTransformer3(nn.Module):
    def __init__(self,token_space_dim : int, embed_dim : int, n_downsamples : int, n_stacks : int,
                 n_heads : int, key_size : int, ffn_embed_dim : int, pad_token : int):

        super().__init__()
        self.residuals = [0] * n_downsamples
        self.n_downsamples = n_downsamples
        self.pad_token = pad_token
        self.embed = partial(F.one_hot, num_classes = token_space_dim)
        apply_rope = partial(RoPE, base_freq = 10000)
                

        self.stem = Stem(token_space_dim, embed_dim)
        self.encoder = SequenceEncoder(embed_dim, n_downsamples, residuals=self.residuals)
        self.transformer_tower = TransformerTower(n_stacks, embed_dim, key_size, n_heads, ffn_embed_dim, apply_rope)
        self.decoder = SequenceDecoder(embed_dim, n_downsamples, residuals=self.residuals)
        self.lm_head = Lm_head(embed_dim, token_space_dim)

    def forward(self, x : torch.Tensor, attn_mask : torch.Tensor | None = None) -> torch.Tensor :
        # temporaly fpatches sequence length bug
        i = random.choice([1, -1])
        x = torch.cat([x[:, :i], x[:, i+1:]], dim=1) if i != -1 else x[:, :-1]
        if attn_mask is not None:
            attn_mask = torch.cat([attn_mask[:, :i], attn_mask[:, i+1:]], dim=1) if i != -1 else attn_mask[:, :-1]

        stride = 2 ** self.n_downsamples
        remainder = x.shape[1] % stride
        if remainder != 0:
            pad_len = stride - remainder
            if pad_len < remainder:
                x = F.pad(x, (0, pad_len), value=self.pad_token)
                if attn_mask is not None:
                    attn_mask = F.pad(attn_mask, (0, pad_len), value=0)
            else:
                x = x[:, :-remainder]
                if attn_mask is not None:
                    attn_mask = attn_mask[:, :-remainder]

        x = self.embed(x).float()
        x = self.stem(x)
        x = self.encoder(x)

        if attn_mask is not None:
            attn_mask = attn_mask.float().unsqueeze(1)
            for _ in range(self.n_downsamples):
                attn_mask = F.avg_pool1d(attn_mask, kernel_size=2, stride=2)
            attn_mask = (attn_mask.squeeze(1) >= 1.0).long()
            attn_mask = attn_mask.unsqueeze(1).unsqueeze(1)   # (B, L) → (B, 1, 1, L), broadcast su H e L_query
            
        x = self.transformer_tower(x, attn_mask)
        x = self.decoder(x)
        x = self.lm_head(x)
        return x
        
