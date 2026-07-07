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

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_model

pytest.importorskip("transformers", reason="groot requires the `groot` extra (transformers)")

from lerobot.policies.groot.modeling_groot import GrootPolicy


class _TiedTinyModel(torch.nn.Module):
    def __init__(self, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(4, 3, dtype=dtype)
        self.lm_head = torch.nn.Linear(3, 4, bias=False, dtype=dtype)
        self.lm_head.weight = self.embedding.weight


def test_groot_assign_loader_materializes_meta_tensors_and_restores_aliases(tmp_path):
    source = _TiedTinyModel()
    with torch.no_grad():
        source.embedding.weight.copy_(torch.arange(12, dtype=torch.float32).view(4, 3))
    model_file = tmp_path / "model.safetensors"
    save_model(source, model_file)

    with torch.device("meta"):
        target = _TiedTinyModel(dtype=torch.bfloat16)

    loaded = GrootPolicy._load_as_safetensor(target, str(model_file), "cpu", strict=True)

    assert loaded is target
    assert not any(parameter.is_meta for parameter in target.parameters())
    assert target.embedding.weight is target.lm_head.weight
    assert target.embedding.weight.dtype is torch.bfloat16
    torch.testing.assert_close(
        target.embedding.weight,
        source.embedding.weight.to(torch.bfloat16),
    )


def test_groot_finetuned_checkpoint_policy_is_constructed_on_meta_without_base_weights():
    class _TinyGrootPolicy(GrootPolicy):
        def __init__(self, config, *, _load_pretrained_weights=True, **kwargs) -> None:
            torch.nn.Module.__init__(self)
            self.config = config
            self.loaded_base_weights = _load_pretrained_weights
            self.weight = torch.nn.Parameter(torch.empty(2))

    policy = _TinyGrootPolicy._create_finetuned_checkpoint_policy(SimpleNamespace())

    assert policy.weight.is_meta
    assert not policy.loaded_base_weights
