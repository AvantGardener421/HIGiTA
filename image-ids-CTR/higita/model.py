import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


def _length_to_pad_mask(lengths, max_len):
    # True means padding position.
    idx = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return idx >= lengths.unsqueeze(1)


class VisualEncoder(nn.Module):
    def __init__(self, hidden_dim, pretrained=True):
        super(VisualEncoder, self).__init__()
        # Strictly use ResNet-50 front three stages: layer1/layer2/layer3.
        if pretrained:
            try:
                backbone = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
            except Exception:
                try:
                    backbone = tv_models.resnet50(pretrained=True)
                except Exception:
                    backbone = tv_models.resnet50(weights=None)
        else:
            try:
                backbone = tv_models.resnet50(weights=None)
            except TypeError:
                backbone = tv_models.resnet50(pretrained=False)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # H/4
        self.layer2 = backbone.layer2  # H/8
        self.layer3 = backbone.layer3  # H/16

        self.proj_s = nn.Sequential(
            nn.Conv2d(512, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.proj_r = nn.Sequential(
            nn.Conv2d(1024, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x2 = self.layer2(x)
        fs = self.proj_s(x2)   # H/8
        fr = self.proj_r(self.layer3(x2))  # H/16
        return fs, fr


class MGFMI(nn.Module):
    def __init__(self, hidden_dim):
        super(MGFMI, self).__init__()
        # Paper uses deconv for upsample path.
        self.up_from_r = nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1, bias=False)
        self.up_bn = nn.BatchNorm2d(hidden_dim)
        self.down_from_s = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False)
        self.down_bn = nn.BatchNorm2d(hidden_dim)

    def forward(self, fs, fr):
        # Eq. (1)-(2): element-wise sum with deconv upsampling.
        fr_up = self.up_bn(self.up_from_r(fr))
        fs_hat = fs + fr_up

        # Reverse path: downsample refined stroke then add radical representation.
        fs_down = self.down_bn(self.down_from_s(fs_hat))
        fr_hat = fr + fs_down
        return fs_hat, fr_hat


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, hidden_dim, num_heads, num_layers, dropout):
        super(TextEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, token_ids, lengths=None):
        x = self.embedding(token_ids)
        if lengths is not None:
            pad_mask = _length_to_pad_mask(lengths, token_ids.shape[1])
        else:
            pad_mask = token_ids.eq(0)
        return self.encoder(x, src_key_padding_mask=pad_mask)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(F.relu(self.w1(x))))


class DecoderStyleCrossBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super(DecoderStyleCrossBlock, self).__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = PositionwiseFeedForward(hidden_dim, hidden_dim * 4, dropout=0.1)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, query, key_value, key_padding_mask=None):
        out, _ = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(query + out)
        x = self.norm2(x + self.ffn(x))
        return x


class DecoderStyleSelfBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super(DecoderStyleSelfBlock, self).__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = PositionwiseFeedForward(hidden_dim, hidden_dim * 4, dropout=0.1)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x, key_padding_mask=None):
        out, _ = self.attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + out)
        x = self.norm2(x + self.ffn(x))
        return x


class MGFMT(nn.Module):
    def __init__(self, hidden_dim, num_heads, layers):
        super(MGFMT, self).__init__()
        self.scab_r2s = nn.ModuleList([DecoderStyleCrossBlock(hidden_dim, num_heads) for _ in range(layers)])
        self.scab_s2r = nn.ModuleList([DecoderStyleCrossBlock(hidden_dim, num_heads) for _ in range(layers)])
        self.gsab = nn.ModuleList([DecoderStyleSelfBlock(hidden_dim, num_heads) for _ in range(layers)])

    def forward(self, q_r, q_s, r_pad_mask=None, s_pad_mask=None):
        for i in range(len(self.gsab)):
            # Symmetrical cross-attention should read from the same layer inputs.
            q_r_in, q_s_in = q_r, q_s
            q_s = self.scab_r2s[i](query=q_s_in, key_value=q_r_in, key_padding_mask=r_pad_mask)
            q_r = self.scab_s2r[i](query=q_r_in, key_value=q_s_in, key_padding_mask=s_pad_mask)
            mix = torch.cat([q_r, q_s], dim=1)
            if r_pad_mask is not None and s_pad_mask is not None:
                mix_mask = torch.cat([r_pad_mask, s_pad_mask], dim=1)
            else:
                mix_mask = None
            mix = self.gsab[i](mix, key_padding_mask=mix_mask)
            q_r, q_s = torch.split(mix, [q_r.shape[1], q_s.shape[1]], dim=1)
        return q_r, q_s


class TSDecoupler(nn.Module):
    def __init__(self, hidden_dim):
        super(TSDecoupler, self).__init__()
        self.detail_proj = nn.Linear(hidden_dim, hidden_dim)
        self.struct_proj = nn.Linear(hidden_dim, hidden_dim)
        self.struct_gate = nn.Linear(hidden_dim, 1)
        self.detail_norm = nn.LayerNorm(hidden_dim)

    def forward(self, seq, pad_mask=None):
        detail_tokens = self.detail_norm(self.detail_proj(seq))
        detail_tokens = F.normalize(detail_tokens, dim=-1)

        struct_tokens = F.normalize(self.struct_proj(seq), dim=-1)
        gate = self.struct_gate(seq).squeeze(-1)
        if pad_mask is not None:
            neg_inf = torch.finfo(gate.dtype).min
            gate = gate.masked_fill(pad_mask, neg_inf)
        weights = torch.softmax(gate, dim=1).unsqueeze(-1)
        struct_seq = self.struct_proj(seq)
        struct_vec = torch.sum(weights * struct_seq, dim=1)
        struct_vec = F.normalize(struct_vec, dim=-1)
        if pad_mask is not None:
            valid = (~pad_mask).unsqueeze(-1).to(detail_tokens.dtype)
            detail_tokens = detail_tokens * valid
            struct_tokens = struct_tokens * valid
        return detail_tokens, struct_tokens, struct_vec


class HiGITAModel(nn.Module):
    def __init__(
        self,
        hidden_dim,
        num_heads,
        num_layers,
        dropout,
        resnet_pretrained,
        radical_vocab_size,
        stroke_vocab_size,
        structure_vocab_size,
    ):
        super(HiGITAModel, self).__init__()
        self.visual = VisualEncoder(hidden_dim, pretrained=resnet_pretrained)
        self.mgfm_i = MGFMI(hidden_dim)
        self.to_u = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False)
        self.to_u_bn = nn.BatchNorm2d(hidden_dim)

        self.radical_encoder = TextEncoder(radical_vocab_size, hidden_dim, num_heads, num_layers, dropout)
        self.stroke_encoder = TextEncoder(stroke_vocab_size, hidden_dim, num_heads, num_layers, dropout)
        self.mgfm_t = MGFMT(hidden_dim, num_heads, layers=3)
        self.tsd = TSDecoupler(hidden_dim)
        self.structure_embedding = nn.Embedding(structure_vocab_size, hidden_dim)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.fcc_lambda_param = nn.Parameter(torch.tensor(5.0))

    def _pool_map(self, feat):
        x = self.pool(feat).flatten(1)
        return F.normalize(self.proj(x), dim=-1)

    def _pool_seq(self, seq, pad_mask=None):
        if pad_mask is None:
            x = seq.mean(dim=1)
        else:
            valid = (~pad_mask).unsqueeze(-1).to(seq.dtype)
            denom = valid.sum(dim=1).clamp_min(1.0)
            x = (seq * valid).sum(dim=1) / denom
        return F.normalize(self.proj(x), dim=-1)

    def _map_tokens(self, feat):
        b, c, h, w = feat.shape
        tokens = feat.view(b, c, h * w).transpose(1, 2).contiguous()
        return F.normalize(tokens, dim=-1)

    def forward(self, images, radical_ids, stroke_ids, structure_ids, radical_lengths=None, stroke_lengths=None):
        fs, fr = self.visual(images)
        fs_hat, fr_hat = self.mgfm_i(fs, fr)
        fu = self.to_u_bn(self.to_u(fr_hat))

        q_r = self.radical_encoder(radical_ids, radical_lengths)
        q_s = self.stroke_encoder(stroke_ids, stroke_lengths)
        r_mask = _length_to_pad_mask(radical_lengths, radical_ids.shape[1]) if radical_lengths is not None else radical_ids.eq(0)
        s_mask = _length_to_pad_mask(stroke_lengths, stroke_ids.shape[1]) if stroke_lengths is not None else stroke_ids.eq(0)
        q_r_hat, q_s_hat = self.mgfm_t(q_r, q_s, r_pad_mask=r_mask, s_pad_mask=s_mask)

        d_s, u_tok_s, u_s = self.tsd(q_s, pad_mask=s_mask)
        d_r, u_tok_r, u_r = self.tsd(q_r, pad_mask=r_mask)
        d_shat, u_tok_shat, u_shat = self.tsd(q_s_hat, pad_mask=s_mask)
        d_rhat, u_tok_rhat, u_rhat = self.tsd(q_r_hat, pad_mask=r_mask)
        u_label = F.normalize(self.structure_embedding(structure_ids), dim=-1)
        u_text = F.normalize((u_shat + u_rhat + u_label) / 3.0, dim=-1)

        out = {
            "img_s": self._pool_map(fs),
            "img_r": self._pool_map(fr),
            "img_shat": self._pool_map(fs_hat),
            "img_rhat": self._pool_map(fr_hat),
            "img_u": self._pool_map(fu),
            "txt_s": self._pool_seq(q_s, s_mask),
            "txt_r": self._pool_seq(q_r, r_mask),
            "txt_shat": self._pool_seq(q_s_hat, s_mask),
            "txt_rhat": self._pool_seq(q_r_hat, r_mask),
            "txt_u": u_text,
            "d_s": d_s,
            "d_r": d_r,
            "d_shat": d_shat,
            "d_rhat": d_rhat,
            "u_tok_s": u_tok_s,
            "u_tok_r": u_tok_r,
            "u_tok_shat": u_tok_shat,
            "u_tok_rhat": u_tok_rhat,
            "img_tokens_shat": self._map_tokens(fs_hat),
            "img_tokens_rhat": self._map_tokens(fr_hat),
            "img_tokens_s": self._map_tokens(fs),
            "img_tokens_r": self._map_tokens(fr),
            "img_tokens_u": self._map_tokens(fu),
            "d_s_mask": s_mask,
            "d_r_mask": r_mask,
            "d_shat_mask": s_mask,
            "d_rhat_mask": r_mask,
            "u_tok_s_mask": s_mask,
            "u_tok_r_mask": r_mask,
            "u_tok_shat_mask": s_mask,
            "u_tok_rhat_mask": r_mask,
            "fcc_lambda": F.softplus(self.fcc_lambda_param),
        }
        return out

    @torch.no_grad()
    def encode_images_for_retrieval(self, images):
        fs, fr = self.visual(images)
        fs_hat, fr_hat = self.mgfm_i(fs, fr)
        fu = self.to_u_bn(self.to_u(fr_hat))
        q = self._pool_map(fs_hat)
        u = self._pool_map(fu)
        return F.normalize((q + u) * 0.5, dim=-1)

    @torch.no_grad()
    def encode_text_for_retrieval(self, radical_ids, stroke_ids, structure_ids, radical_lengths=None, stroke_lengths=None):
        q_r = self.radical_encoder(radical_ids, radical_lengths)
        q_s = self.stroke_encoder(stroke_ids, stroke_lengths)
        r_mask = _length_to_pad_mask(radical_lengths, radical_ids.shape[1]) if radical_lengths is not None else radical_ids.eq(0)
        s_mask = _length_to_pad_mask(stroke_lengths, stroke_ids.shape[1]) if stroke_lengths is not None else stroke_ids.eq(0)
        q_r_hat, q_s_hat = self.mgfm_t(q_r, q_s, r_pad_mask=r_mask, s_pad_mask=s_mask)
        d_s, _, u_s = self.tsd(q_s_hat, pad_mask=s_mask)
        _, _, u_r = self.tsd(q_r_hat, pad_mask=r_mask)
        u_label = F.normalize(self.structure_embedding(structure_ids), dim=-1)

        q = self._pool_seq(d_s, s_mask)
        u = F.normalize((u_s + u_r + u_label) / 3.0, dim=-1)
        return F.normalize((q + u) * 0.5, dim=-1)
