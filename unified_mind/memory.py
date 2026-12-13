import torch
import torch.nn as nn


class DenseSemanticCore(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, q_centered):
        return self.net(q_centered)


class NeuralMemoryBank:
    def __init__(self, batch_size, max_slots, d_model, device):
        self.B = batch_size
        self.max_slots = max_slots
        self.d_model = d_model
        self.device = device
        self.reset()

    def reset(self):
        self.h_raw = torch.zeros(self.B, self.max_slots, self.d_model, device=self.device)
        self.y_ids = torch.zeros(self.B, self.max_slots, dtype=torch.long, device=self.device)
        self.valid = torch.zeros(self.B, self.max_slots, dtype=torch.bool, device=self.device)
        self.is_distractor = torch.zeros(self.B, self.max_slots, dtype=torch.bool, device=self.device)
        self.decay = torch.ones(self.B, self.max_slots, device=self.device)
        self.age = torch.zeros(self.B, self.max_slots, dtype=torch.long, device=self.device)
        self.ptr = torch.zeros(self.B, dtype=torch.long, device=self.device)

        self.k_cached = None
        self.v_cached = None
        self.dense_protos = None
        self.replay_k = None
        self.replay_e = None
        self.replay_seen = 0
        self.sleep_count = 0

    def step_decay(self, factor):
        self.decay.mul_(factor)
        self.age[self.valid] += 1

    @torch.no_grad()
    def write_batch(self, h_chunk, y_chunk, write_mask, is_distractor=False, model=None):
        B, T, D = h_chunk.shape
        h_det = h_chunk.detach().float()
        y_det = y_chunk.detach()

        for b in range(B):
            idxs = torch.nonzero(write_mask[b], as_tuple=False).squeeze(-1)
            if idxs.numel() == 0:
                continue
            n = idxs.numel()
            h_sel = h_det[b, idxs]
            y_sel = y_det[b, idxs]

            p = int(self.ptr[b].item())
            positions = (torch.arange(n, device=self.device) + p) % self.max_slots
            self.h_raw[b, positions] = h_sel
            self.y_ids[b, positions] = y_sel
            self.valid[b, positions] = True
            self.is_distractor[b, positions] = is_distractor
            self.decay[b, positions] = 1.0
            self.age[b, positions] = 0
            self.ptr[b] = (p + n) % self.max_slots

            if model is not None:
                if self.k_cached is None:
                    self.k_cached = torch.zeros(self.B, self.max_slots, D, device=self.device)
                    self.v_cached = torch.zeros(self.B, self.max_slots, D, device=self.device)
                self.k_cached[b, positions] = model.project_key_centered(h_sel).float()
                self.v_cached[b, positions] = model.project_val(h_sel, y_sel).float()

    def occupancy(self, b=0):
        return self.valid[b].float().mean().item()
