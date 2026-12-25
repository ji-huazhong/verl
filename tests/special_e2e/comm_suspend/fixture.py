# Copyright 2026 The verl contributors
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
"""Make synthetic V1 smoke-test data, leaving the pretrained Qwen3.5-4B directory read-only."""

import json
import sys
from pathlib import Path


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    # Synthetic score to exercise GRPO updates, not a measure of model quality.
    return (sum(map(ord, solution_str)) % 97) / 96.0


def create(model, output):
    import pyarrow as pa
    import pyarrow.parquet as pq

    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", {})
    if (config.get("model_type"), text.get("num_hidden_layers"), text.get("hidden_size")) != ("qwen3_5", 32, 2560):
        raise ValueError(f"Expected a Qwen3.5-4B checkpoint at {model}")
    index = model / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    size = sum((model / shard).stat().st_size for shard in shards)
    if size < 9_300_000_000 or config.get("quantization_config"):
        raise ValueError("Expected complete, unquantized Qwen3.5-4B weights")
    print(f"Qwen3.5-4B checkpoint {model} ({len(shards)} shards, {size} bytes)")
    rows = [
        {
            "data_source": "comm_smoke",
            "prompt": [{"role": "user", "content": f"Explain two ways to add {i} and 37 with a worked example."}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": str(i + 37)},
            "extra_info": {"index": i, "split": "train"},
        }
        for i in range(128)
    ]
    pq.write_table(pa.Table.from_pylist(rows), output / "prompts.parquet")


if __name__ == "__main__":
    create(Path(sys.argv[1]), Path(sys.argv[2]))
