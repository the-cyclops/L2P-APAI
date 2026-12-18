from dataclasses import dataclass
from typing import Literal


@dataclass
class L2PConfig:
    # Dataset and scenario specific (required)
    scenario: Literal["class", "domain"]
    num_classes: int
    num_tasks: int
    pool_size: int                  # M: total number of prompts in the pool.
    num_selected: int                      # N: number of prompts selected per instance
    use_diversified_selection: bool # encourage the query mechanism to select diverse prompts

    # Backbone and prompt architecture
    model_name: str = "vit_base_patch16_224"
    pretrained: bool = True
    embedding_dim: int = 768        # D: embedding dimension of the backbone model
    prompt_length: int = 5          # L_p: token length of a single prompt

    # Ablation switches
    # HOW TO ADD NEW ABLATION SWITCHES SAFELY:
    # Add a new field here with a default matching the standard L2P behavior
    # (e.g., `use_learnable_keys: bool = True`), then read it inside a dedicated
    # method in `PromptPool` or `L2PModel`. Existing experiments stay untouched.
    use_prompt_pool: bool = True
    use_learnable_keys: bool = True

    # Optimization - default values from the original L2P paper
    lr: float = 0.03
    lambda_surrogate: float = 0.5
    batch_size: int = 64
    epochs_per_task: int = 5
    seed: int = 42
    device: str = "cuda"