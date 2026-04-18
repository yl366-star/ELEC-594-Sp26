import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    def __init__(
        self,
        image_dim=2048,
        track_dim=128,
        embed_dim=256,
        num_heads=8,
        ff_dim=1024,
        out_dim=None,
        dropout=0.0,
    ):
        super().__init__()

        if out_dim is None:
            out_dim = image_dim

        self.image_in = nn.Conv2d(image_dim, embed_dim, kernel_size=1)
        self.track_k_proj = nn.Linear(track_dim, embed_dim)
        self.track_v_proj = nn.Linear(track_dim, embed_dim)

        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, out_dim, kernel_size=3, padding=1),
        )

        self.image_res_proj = nn.Identity() if image_dim == out_dim else nn.Conv2d(image_dim, out_dim, kernel_size=1)

    def forward(self, image_features, track_tokens, track_valid_mask=None):
        if track_tokens.dim() == 4:
            B, N, P, C = track_tokens.shape
            track_tokens = track_tokens.reshape(B*N, P, C)
        
        B, _, H, W = image_features.shape

        # print(f"CrossAttentionFusion forward: B={B}, H={H}, W={W}")
        # print(f"CrossAttentionFusion forward: track_tokens shape: {track_tokens.shape}, track_valid_mask shape: {track_valid_mask.shape if track_valid_mask is not None else None}")
        # print("CrossAttentionFusion forward: image_features shape:", image_features.shape)

        q_spatial = self.image_in(image_features)
        q = q_spatial.flatten(2).transpose(1, 2)

        k = self.track_k_proj(track_tokens)
        v = self.track_v_proj(track_tokens)

        k = k.squeeze(0)
        v = v.squeeze(0)

        key_padding_mask = None
        if track_valid_mask is not None:
            key_padding_mask = ~track_valid_mask.bool()
        
        # print(f"q shape: {q.shape}, k shape: {k.shape}, v shape: {v.shape}, key_padding_mask shape: {key_padding_mask.shape if key_padding_mask is not None else None}")

        attn_out, _ = self.attn(
            query=q,
            key=k,
            value=v,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

        x = self.norm1(q + attn_out)
        x = self.norm2(x + self.ffn(x))

        x = x.transpose(1, 2).reshape(B, -1, H, W)
        x = self.out_proj(x)

        return self.image_res_proj(image_features) + x


class FusionModule(nn.Module):
    def __init__(
        self,
        num_blocks=2,
        image_dim=2048,
        track_dim=128,
        embed_dim=256,
        num_heads=8,
        ff_dim=1024,
        out_dim=None,
        dropout=0.0,
    ):  
        super().__init__()

        if out_dim is None:
            out_dim = image_dim

        blocks = []
        for i in range(num_blocks):
            in_dim = image_dim if i == 0 else out_dim
            blocks.append(
                CrossAttentionFusion(
                    image_dim=in_dim,
                    track_dim=track_dim,
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ff_dim=ff_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, image_features, track_tokens, track_valid_mask=None):
        x = image_features
        # print(f"Initial image_features shape: {image_features.shape}, track_tokens shape: {track_tokens.shape}, track_valid_mask shape: {track_valid_mask.shape if track_valid_mask is not None else None}")
        for block in self.blocks:
            x = block(x, track_tokens, track_valid_mask)
        return x