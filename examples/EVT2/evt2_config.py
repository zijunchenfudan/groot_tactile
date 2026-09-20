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

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


# Tienkung humanoid, layout "body29 + root6 + hand12" (see meta/info.json "encoding").
evt2_config = {
    # Single head camera; key matches "video" in meta/modality.json
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["ego_view"],
    ),
    # Proprioception is the puppet (follower) side, current frame only.
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "body",  # 29 leg/waist/arm joints
            "root",  # 6-d rot6d root orientation
            "hand",  # 12 end-effector commands (6 per hand)
        ],
    ),
    # Fingertip tactile, 10 sensors x 4 channels, read from the separate
    # observation.tactile column. Its own modality rather than a state group so it
    # can carry a 30-frame window (1 s at 30 fps) while state stays single-frame:
    # contact dynamics need the history, proprioception does not, and this leaves
    # state_encoder's input width - and its pretrained weights - untouched.
    #
    # Channel 4 of each sensor is already log-scaled in this dataset. Sensors 6
    # (dims 20-23) and 10 (dims 36-38) read dead and are left in rather than
    # sliced out; the encoder's contact gate holds a constant-reading finger off
    # on its own.
    #
    # Negative delta_indices require --allow-padding, otherwise episode-start
    # samples silently read frames from the end of the episode.
    "tactile": ModalityConfig(
        delta_indices=list(range(-29, 1)),  # 29 frames of history + current
        modality_keys=["tactile"],
    ),
    # Actions are the master (leader) side, horizon 40 to match
    # info.json "action_horizon_intended" and the base model's action_horizon
    "action": ModalityConfig(
        delta_indices=list(range(40)),
        modality_keys=[
            "body",
            "root",
            "hand",
        ],
        action_configs=[
            # body: RELATIVE = delta from current joint state, same as the
            # arm/leg entries in the pre-registered G1 whole-body config
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # root: ABSOLUTE. The data is already frame-to-frame delta-encoded
            # ("EncD(M_t, M_{t-1})" in info.json), so a second relative pass
            # would subtract the state a second time. rot6d only (no xyz), so
            # this stays NON_EEF/DEFAULT rather than XYZ_ROT6D.
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # hand: ABSOLUTE target positions, same rationale as the G1 hands
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    # Key matches the "human.task_description" entry in meta/modality.json
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(evt2_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
