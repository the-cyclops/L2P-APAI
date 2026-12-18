import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from config import L2PConfig


class PromptPool(nn.Module):
    def __init__(self, cfg: L2PConfig):
        super().__init__()

        # define M (pool_size), N (num_selected), L_p (prompt_length), D (embedding_dim)
        # get from cfg
        self.cfg = cfg
        self.M = cfg.pool_size if cfg.use_prompt_pool else 1
        self.N = cfg.num_selected if cfg.use_prompt_pool else 1
        self.L_p = cfg.prompt_length
        self.D = cfg.embedding_dim

        assert self.N <= self.M, f"num_selected ({self.N}) cannot exceed pool_size ({self.M})"

        # Learnable prompt pool P of shape (M, L_p, D), initialized uniformly in [-1, 1]
        self.prompts = nn.Parameter(torch.randn(self.M, self.L_p, self.D))
        nn.init.uniform_(self.prompts, -1, 1)

        # Learnable keys K of shape (M, D), initialized uniformly in [-1, 1]
        if cfg.use_prompt_pool and cfg.use_learnable_keys:
            self.keys = nn.Parameter(torch.randn(self.M, self.D))
            nn.init.uniform_(self.keys, -1, 1)
        else: # Register keys as None when use_learnable_keys = False (ablation case).
            self.register_parameter("keys", None)

        # Historical prompt usage across past tasks (used to penalize overused prompts)
        self.register_buffer("prompt_freq", torch.zeros(self.M, dtype=torch.float32))
        # Temporary prompt usage counter for the current task (merged into prompt_freq at task end)
        self.register_buffer("current_task_counts", torch.zeros(self.M, dtype=torch.float32))

    def get_keys(self) -> torch.Tensor:
        if self.cfg.use_learnable_keys:
            return self.keys
        return self.prompts.mean(dim=1) # average over the token dimension to get a single key vector per prompt

    def update_frequency_after_task(self):
        self.prompt_freq += self.current_task_counts # update the historical frequency with the counts from the current task
        self.current_task_counts.zero_() # reset the current task counts for the next task

    def forward(self, query: torch.Tensor) -> dict:

        B = query.shape[0] # extract batch size from the query tensor

        # Ablation: single shared prompt without pool
        if not self.cfg.use_prompt_pool:
            # broadcasting along the batch dimension (B, L_p, D)
            batched_prompts = self.prompts.expand(B, -1, -1) 
            return {
                "selected_prompts": batched_prompts, # the only prompt is selected for all instances in the batch
                "surrogate_loss": torch.tensor(0.0, device=query.device), # no surrogate loss when not using a prompt pool
                "selected_indices": torch.zeros((B, 1), dtype=torch.long, device=query.device), # list of selected indices (all zeros since there's only one prompt)
            }

        # Fetch the M key vectors of shape (M, D) (either learnable keys or mean of prompts)
        keys = self.get_keys()
        # Normalize each image query vector to length 1 along the feature dimension D
        query_norm = F.normalize(query, p=2, dim=-1)
        # Normalize each key vector to length 1 along the feature dimension D
        keys_norm = F.normalize(keys, p=2, dim=-1)
        # compute the cosine distance between each query and each key, resulting in a (B, M) tensor
        cosine_dist = 1.0 - torch.matmul(query_norm, keys_norm.t())

        # Optional frequency penalty during training
        if self.training and self.cfg.use_diversified_selection and self.prompt_freq.sum() > 0:
            norm_freq = self.prompt_freq / self.prompt_freq.sum()
            selection_score = cosine_dist * norm_freq.unsqueeze(0) # penalization
        else:
            selection_score = cosine_dist

        # argmin
        _, top_indices = torch.topk(selection_score, k=self.N, dim=1, largest=False)

        # update counters for future penalization
        if self.training:
            counts = torch.bincount(top_indices.view(-1), minlength=self.M).float()
            self.current_task_counts += counts

        # Gather selected prompts and flatten along token dimension: (B, N * L_p, D)
        selected_prompts = self.prompts[top_indices].view(B, self.N * self.L_p, self.D)

        # Surrogate loss on pure cosine distances of selected keys
        # for each selected key for sample x, compute the cosine distance to the query and sum them up, then average over the batch
        selected_distances = torch.gather(cosine_dist, dim=1, index=top_indices)
        surrogate_loss = selected_distances.sum(dim=1).mean()

        return {
            "selected_prompts": selected_prompts,
            "surrogate_loss": surrogate_loss,
            "selected_indices": top_indices,
        }