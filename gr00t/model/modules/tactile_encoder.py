# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import torch
from torch import nn
import torch.nn.functional as F


def sincos_time_encoding(
    positions: torch.Tensor,
    dim: int,
    min_period: float = 2 * math.pi,
    max_period: float = 10000.0,
) -> torch.Tensor:
    """Sine-cosine encoding of scalar positions -> ``[len(positions), dim]``.

    ``positions`` holds each frame's offset from the current step (0 for the
    newest frame, negative going back), so the encoding says "how old is this
    frame" rather than where it sits in the episode.
    """
    if dim % 2 != 0:
        raise ValueError(f"time encoding dim ({dim}) must be even")
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** fraction
    angles = positions.to(torch.float32)[:, None] / period[None, :] * 2 * math.pi
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class TactileEncoder(nn.Module):
    """Turn a window of fingertip tactile readings into one token per finger.

    Input is the normalized tactile tensor ``[B, H, tactile_dim]`` produced by
    the tactile modality, whose ``delta_indices`` set ``H`` independently of the
    state modality's window: contact dynamics need a long history, proprioception
    does not, and keeping the two separate leaves ``state_encoder`` — and its
    pretrained weights — untouched.

    Per finger, per frame a linear+SiLU maps that finger's channels into
    ``hidden_dim``; a learned finger-identity embedding and a sine-cosine
    frame-age encoding are added; the frames are pooled by attention that
    queries with the newest frame; one projection then lifts the pooled vector
    to ``target_width``.

    Three properties are deliberate:

    * ``out_proj`` is zero-initialised, so at step 0 the pooled history
      contributes exactly nothing and the module behaves as "current frame
      only". The history pathway is learned gradually, which keeps a freshly
      added encoder from destabilising a finetune that starts from pretrained
      action-head weights.
    * The per-frame MLP is shared across fingers (10x the effective data per
      parameter), so ``finger_embedding`` is what makes the tokens
      distinguishable. Without it they would be permutation-equivalent and the
      DiT could not tell one finger from another.
    * Pooling runs at ``hidden_dim`` and only the pooled vector is projected to
      ``target_width``, so the wide projection runs once per finger rather than
      once per (frame, finger).

    There is no input LayerNorm: the state/action processor already min-max
    normalizes tactile with dataset statistics, and normalizing again across a
    finger's few heterogeneous channels would remove exactly the contact
    *magnitude* the signal carries.
    """

    def __init__(
        self,
        tactile_dim: int,
        num_fingers: int,
        target_width: int,
        hidden_dim: int = 256,
        max_history: int = 1,
        gating: bool = False,
        contact_baseline: list[float] | None = None,
        contact_threshold: float = 0.1,
    ):
        super().__init__()
        if tactile_dim % num_fingers != 0:
            raise ValueError(
                f"tactile_dim {tactile_dim} is not divisible by num_fingers {num_fingers}"
            )
        if hidden_dim % 2 != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be even for the time encoding")

        self.tactile_dim = tactile_dim
        self.num_fingers = num_fingers
        self.channels_per_finger = tactile_dim // num_fingers
        self.hidden_dim = hidden_dim
        self.target_width = target_width
        self.max_history = max_history
        self.gating = gating
        self.contact_threshold = contact_threshold

        self.linear_in = nn.Linear(self.channels_per_finger, hidden_dim)
        self.finger_embedding = nn.Embedding(num_fingers, hidden_dim)
        nn.init.normal_(self.finger_embedding.weight, mean=0.0, std=0.02)

        self.qk_norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)

        self.linear_out = nn.Linear(hidden_dim, target_width)
        self.semantic_norm = nn.LayerNorm(target_width, elementwise_affine=False)

        # Non-persistent buffers: both derive from config, so they stay out of the
        # state dict and never surface as missing/unexpected checkpoint keys.
        positions = torch.arange(max_history, dtype=torch.float32) - (max_history - 1)
        self.register_buffer(
            "time_encoding", sincos_time_encoding(positions, hidden_dim), persistent=False
        )
        # Value each tactile channel takes when nothing touches the sensor, in the
        # processor's normalized space. Raw zero does not map to zero under min-max
        # normalization, so calibrate this from the dataset before enabling gating.
        if contact_baseline is None:
            baseline = torch.zeros(self.channels_per_finger, dtype=torch.float32)
        else:
            baseline = torch.tensor(contact_baseline, dtype=torch.float32)
            if baseline.shape != (self.channels_per_finger,):
                raise ValueError(
                    f"contact_baseline must have {self.channels_per_finger} entries "
                    f"(channels per finger), got {tuple(baseline.shape)}"
                )
        self.register_buffer("contact_baseline", baseline, persistent=False)

    def contact_gate(self, per_finger: torch.Tensor) -> torch.Tensor:
        """Hard 0/1 gate per finger from ``[B, H, F, C]`` -> ``[B, F]``.

        A finger counts as in contact when its RMS deviation from the no-contact
        baseline peaks above ``contact_threshold`` anywhere in the window. Using
        the peak over the window rather than the current frame bridges the
        momentary force dips that show up mid-grasp.

        A finger whose sensor is dead reads a constant, so its deviation stays at
        zero and the gate holds it off for free.
        """
        deviation = per_finger - self.contact_baseline.to(per_finger.dtype)
        rms = deviation.pow(2).mean(dim=-1).sqrt()  # [B, H, F]
        return (rms.amax(dim=1) > self.contact_threshold).to(per_finger.dtype)  # [B, F]

    def forward(self, tactile: torch.Tensor) -> torch.Tensor:
        """``[B, H, tactile_dim]`` -> ``[B, num_fingers, target_width]``."""
        if tactile.ndim != 3:
            raise ValueError(f"expected tactile of shape [B, H, D], got {tuple(tactile.shape)}")
        batch_size, horizon, _ = tactile.shape
        if horizon > self.max_history:
            raise ValueError(
                f"tactile history {horizon} exceeds the encoder's max_history {self.max_history}"
            )
        per_finger = tactile.reshape(
            batch_size, horizon, self.num_fingers, self.channels_per_finger
        )

        tokens = F.silu(self.linear_in(per_finger))  # [B, H, F, hidden]
        finger_pe = self.finger_embedding.weight.to(tokens.dtype)  # [F, hidden]

        if horizon == 1:
            pooled = tokens[:, 0] + finger_pe[None]
        else:
            # Anchor to the newest frame so a shorter-than-max window still
            # labels its last frame as age 0.
            time_pe = self.time_encoding[-horizon:].to(tokens.dtype)  # [H, hidden]
            tokens = tokens + finger_pe[None, None] + time_pe[None, :, None]

            # Fold fingers into the batch: each finger pools over time independently.
            folded = tokens.permute(0, 2, 1, 3).reshape(
                batch_size * self.num_fingers, horizon, self.hidden_dim
            )
            # QK pre-norm; values stay un-normalized so contact magnitude survives.
            normed = self.qk_norm(folded)
            query = self.q_proj(normed[:, -1:, :])
            key = self.k_proj(normed)
            value = self.v_proj(folded)

            scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.hidden_dim)
            context = torch.matmul(torch.softmax(scores, dim=-1), value)[:, 0]
            context = self.out_proj(context)  # zero-init: no history influence at step 0

            pooled = folded[:, -1, :] + context
            pooled = pooled.reshape(batch_size, self.num_fingers, self.hidden_dim)

        out = self.semantic_norm(self.linear_out(pooled))  # [B, F, target_width]
        if self.gating:
            # Applied after the norm so a gated-off finger is an exact zero vector
            # rather than the norm's learned offset. Hard 0/1 and detached: no
            # gradient flows through the threshold, only through the tokens it keeps.
            out = out * self.contact_gate(per_finger).detach()[..., None].to(out.dtype)
        return out
