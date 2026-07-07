#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

import pytest
import torch
from safetensors.torch import save_model

pytest.importorskip("transformers", reason="groot requires the `groot` extra (transformers)")

from lerobot.policies.groot.modeling_groot import _stream_safetensors_into_model


class _TiedTinyModel(torch.nn.Module):
    def __init__(self, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(4, 3, dtype=dtype)
        self.lm_head = torch.nn.Linear(3, 4, bias=False, dtype=dtype)
        self.lm_head.weight = self.embedding.weight


def test_groot_streaming_loader_preserves_tied_parameters_and_target_dtype(tmp_path):
    source = _TiedTinyModel()
    with torch.no_grad():
        source.embedding.weight.copy_(torch.arange(12, dtype=torch.float32).view(4, 3))
    model_file = tmp_path / "model.safetensors"
    save_model(source, model_file)
    target = _TiedTinyModel(dtype=torch.bfloat16)

    _stream_safetensors_into_model(target, model_file, "cpu", strict=True)

    assert target.embedding.weight is target.lm_head.weight
    assert target.embedding.weight.dtype is torch.bfloat16
    torch.testing.assert_close(target.embedding.weight, source.embedding.weight.to(torch.bfloat16))
