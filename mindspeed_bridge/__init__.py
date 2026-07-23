# Copyright (c) 2026, HUAWEI CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""mindspeed_bridge: Bridge between Megatron-Core and MindSpeed for VLM training.

This module provides integration with MindSpeed's patching mechanism through
a monkey patch of ConfigContainer.validate() to automatically apply MindSpeed
repatch before model.finalize() is called.
"""

from megatron.bridge.training.config import ConfigContainer

_original_validate = ConfigContainer.validate


def _patched_validate(self) -> None:
    """Patched validate that applies MindSpeed repatch before model.finalize().

    This ensures that MindSpeed patches are applied before the model is
    finalized, allowing pack_sequences_in_batch configuration to be properly
    handled by MindSpeed's feature system.
    """

    from mindspeed_bridge.utils.repatch import apply_mindspeed_repatch

    apply_mindspeed_repatch(self)

    _original_validate(self)


ConfigContainer.validate = _patched_validate
