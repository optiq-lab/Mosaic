# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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

# SQuAD v2
if [ ! -f squad.json ]; then
    wget https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -O squad.json
fi

# HotpotQA — try HuggingFace mirror first (CMU host often unreachable)
if [ ! -f hotpotqa.json ]; then
    python -c "
from datasets import load_dataset
ds = load_dataset('hotpot_qa', 'distractor', split='validation')
import json
with open('hotpotqa.json', 'w') as f:
    json.dump([dict(row) for row in ds], f)
print('Downloaded via HuggingFace')
" || wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json -O hotpotqa.json
fi
