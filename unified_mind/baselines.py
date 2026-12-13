import torch
import torch.nn.functional as F


class KNNLMBaseline:
    def __init__(self, max_slots=None, lam=0.25, temp=10.0, top_k=8):
        self.max_slots = max_slots
        self.lam = lam
        self.temp = temp
        self.top_k = top_k
        self.keys, self.vals = [], []

    @torch.no_grad()
    def add(self, h_chunk, y_chunk):
        self.keys.append(F.normalize(h_chunk[0].float(), dim=-1))
        self.vals.append(y_chunk[0])
        if self.max_slots is not None:
            K = torch.cat(self.keys, dim=0)
            V = torch.cat(self.vals, dim=0)
            if K.size(0) > self.max_slots:
                K, V = K[-self.max_slots:], V[-self.max_slots:]
            self.keys, self.vals = [K], [V]

    @torch.no_grad()
    def eval_chunk(self, backbone, xc, yc):
        h = backbone.model(input_ids=xc, use_cache=False).last_hidden_state
        logits = F.linear(h.to(backbone.lm_head.weight.dtype), backbone.lm_head.weight).float()
        P_lm = F.softmax(logits, dim=-1)
        if self.keys:
            K = torch.cat(self.keys, dim=0) if len(self.keys) > 1 else self.keys[0]
            V = torch.cat(self.vals, dim=0) if len(self.vals) > 1 else self.vals[0]
            q = F.normalize(h[0].float(), dim=-1)
            sim = torch.matmul(q, K.T)
            tk = min(self.top_k, K.size(0))
            top_s, top_i = torch.topk(sim, k=tk, dim=-1)
            w = F.softmax(top_s * self.temp, dim=-1)
            P_knn = torch.zeros_like(P_lm)
            P_knn.scatter_add_(2, V[top_i].unsqueeze(0), w.unsqueeze(0))
            lp = torch.log(((1.0 - self.lam) * P_lm + self.lam * P_knn).clamp(min=1e-9))
        else:
            lp = torch.log(P_lm.clamp(min=1e-9))
        return F.nll_loss(lp.reshape(-1, lp.size(-1)), yc.reshape(-1), reduction="none").view_as(yc)
