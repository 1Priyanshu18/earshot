"""XLS-R 300M + Nes2Net-X back-end.

Adapted from https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW
(model_scripts/wav2vec2_Nes2Net_X.py, Tianchi Liu, Apache License 2.0).
Changes: XLS-R is loaded from Hugging Face transformers instead of fairseq, the input width
is a parameter instead of a fixed 1024, and the unused ASTP pooling and demo code are removed.
Module names are kept so the original back-end weights still load.
"""

import math
import re

import torch
import torch.nn as nn
from transformers import Wav2Vec2Config, Wav2Vec2Model


class SEModule(nn.Module):
    def __init__(self, channels, SE_ratio=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, channels // SE_ratio, kernel_size=1, padding=0),
            nn.ReLU(),
            nn.Conv1d(channels // SE_ratio, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, input):
        return input * self.se(input)


class Bottle2neck(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=None, dilation=None, scale=8, SE_ratio=8):
        super().__init__()
        width = int(math.floor(planes / scale))
        self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)
        self.nums = scale - 1
        convs, bns, weighted_sum = [], [], []
        num_pad = math.floor(kernel_size / 2) * dilation
        for i in range(self.nums):
            convs.append(
                nn.Conv2d(
                    width,
                    width,
                    kernel_size=(kernel_size, 1),
                    dilation=(dilation, 1),
                    padding=(num_pad, 0),
                )
            )
            bns.append(nn.BatchNorm2d(width))
            weighted_sum.append(nn.Parameter(torch.ones(1, 1, 1, i + 2) / (i + 2)))
        self.weighted_sum = nn.ParameterList(weighted_sum)
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)
        self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU()
        self.width = width
        self.se = SEModule(planes, SE_ratio)

    def forward(self, x):
        residual = x
        out = self.bn1(self.relu(self.conv1(x))).unsqueeze(-1)  # B, C, T, 1
        spx = torch.split(out, self.width, 1)
        sp = spx[self.nums]
        for i in range(self.nums):
            sp = torch.cat((sp, spx[i]), -1)
            sp = self.bns[i](self.relu(self.convs[i](sp)))
            sp_s = torch.sum(sp * self.weighted_sum[i], dim=-1)
            out = sp_s if i == 0 else torch.cat((out, sp_s), 1)
        out = torch.cat((out, spx[self.nums].squeeze(-1)), 1)
        out = self.se(self.bn3(self.relu(self.conv3(out))))
        return out + residual


class Nested_Res2Net_TDNN(nn.Module):
    def __init__(
        self, Nes_ratio=(8, 8), input_channel=1024, n_output_logits=2, dilation=2, SE_ratio=1
    ):
        super().__init__()
        assert input_channel % Nes_ratio[0] == 0
        self.Nes_ratio = Nes_ratio[0]
        self.C = input_channel // Nes_ratio[0]
        self.Build_in_Res2Nets = nn.ModuleList(
            Bottle2neck(self.C, self.C, 3, dilation, scale=Nes_ratio[1], SE_ratio=SE_ratio)
            for _ in range(self.Nes_ratio - 1)
        )
        self.bns = nn.ModuleList(nn.BatchNorm1d(self.C) for _ in range(self.Nes_ratio - 1))
        self.bn = nn.BatchNorm1d(input_channel)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(input_channel, n_output_logits)

    def forward(self, x):
        spx = torch.split(x, self.C, 1)
        sp, outs = 0, []
        for i in range(self.Nes_ratio - 1):
            sp = self.bns[i](self.relu(self.Build_in_Res2Nets[i](sp + spx[i])))
            outs.append(sp)
        out = self.relu(self.bn(torch.cat([*outs, spx[-1]], 1)))
        return self.fc(out.mean(dim=-1))


class XLSRNes2NetX(nn.Module):
    """Raw 16 kHz audio (B, T) -> logits (B, 2), index 1 = bona fide."""

    def __init__(self, ssl="facebook/wav2vec2-xls-r-300m"):
        super().__init__()
        # the original feeds XLS-R without time masking
        if isinstance(ssl, Wav2Vec2Config):
            self.ssl_model = Wav2Vec2Model(ssl)
        else:
            self.ssl_model = Wav2Vec2Model.from_pretrained(ssl, mask_time_prob=0.0)
        self.ssl_model.config.mask_time_prob = 0.0
        self.Nested_Res2Net_TDNN = Nested_Res2Net_TDNN(
            input_channel=self.ssl_model.config.hidden_size
        )

    def forward(self, x):
        feats = self.ssl_model(x).last_hidden_state  # B, frames, hidden
        return self.Nested_Res2Net_TDNN(feats.transpose(1, 2))


FAIRSEQ_KEYS = [
    (r"^ssl_model\.model\.", "ssl_model."),
    (r"conv_layers\.(\d+)\.0\.", r"conv_layers.\1.conv."),
    (r"conv_layers\.(\d+)\.2\.1\.", r"conv_layers.\1.layer_norm."),
    (r"^ssl_model\.layer_norm\.", "ssl_model.feature_projection.layer_norm."),
    (r"^ssl_model\.post_extract_proj\.", "ssl_model.feature_projection.projection."),
    (r"pos_conv\.0\.bias", "pos_conv_embed.conv.bias"),
    (r"pos_conv\.0\.weight_g", "pos_conv_embed.conv.parametrizations.weight.original0"),
    (r"pos_conv\.0\.weight_v", "pos_conv_embed.conv.parametrizations.weight.original1"),
    (r"\.self_attn_layer_norm\.", ".layer_norm."),
    (r"\.self_attn\.", ".attention."),
    (r"\.fc1\.", ".feed_forward.intermediate_dense."),
    (r"\.fc2\.", ".feed_forward.output_dense."),
    (r"^ssl_model\.mask_emb$", "ssl_model.masked_spec_embed"),
]


def from_fairseq(state_dict):
    """Rename an official (fairseq) checkpoint to this module's names; drops pretraining heads."""
    out = {}
    for k, v in state_dict.items():
        if any(p in k for p in ("final_proj", "project_q", "quantizer")):
            continue
        for pattern, repl in FAIRSEQ_KEYS:
            k = re.sub(pattern, repl, k)
        out[k] = v
    return out
