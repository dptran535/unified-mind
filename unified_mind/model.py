import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import TransformerBlock
from .memory import DenseSemanticCore


class UnifiedMindGraftedQwen(nn.Module):
    def __init__(self, cfg, shared_backbone):
        super().__init__()
        self.cfg = cfg
        D = cfg["d_model"]
        self.backbone = shared_backbone
        self.emb_vocab = self.backbone.lm_head.weight.size(0)

        self.addr_ln = nn.LayerNorm(D)
        self.query_delta = nn.Linear(D, D)
        self.key_delta = nn.Linear(D, D)
        self.register_buffer("key_mean", torch.zeros(D))
        self.register_buffer("key_mean_init", torch.tensor(False))

        self.val_mlp = nn.Sequential(
            nn.Linear(2 * D, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.val_ln = nn.LayerNorm(D)

        self.verify_gate = nn.Sequential(
            nn.Linear(2 * D + 2, D // 4),
            nn.GELU(),
            nn.Linear(D // 4, 1),
        )
        self.mem_scale = nn.Parameter(torch.tensor(0.05))
        self.lambda_logit = nn.Parameter(torch.tensor(0.0))

        self.uncertainty_head = nn.Linear(D, 1)
        self.reason_block = TransformerBlock(D, cfg["n_heads"], cfg["d_ff_organ"], cfg["dropout"])
        self.loop_emb = nn.Embedding(cfg["max_loops"], D)
        self.loop_scale = nn.Parameter(torch.tensor(0.02))

        self.dense_core = DenseSemanticCore(D)

        with torch.no_grad():
            nn.init.zeros_(self.query_delta.weight)
            nn.init.zeros_(self.query_delta.bias)
            nn.init.zeros_(self.key_delta.weight)
            nn.init.zeros_(self.key_delta.bias)

    @property
    def tok_emb_weight(self):
        return self.backbone.model.embed_tokens.weight

    @property
    def lm_head_weight(self):
        return self.backbone.lm_head.weight

    @torch.no_grad()
    def encode_base(self, idx):
        self.backbone.eval()
        return self.backbone.model(input_ids=idx, use_cache=False).last_hidden_state

    def update_key_mean(self, h):
        with torch.no_grad():
            h_n = self.addr_ln(h.float())
            k_raw = h_n + self.key_delta(h_n)
            batch_mean = k_raw.reshape(-1, k_raw.size(-1)).mean(dim=0)
            if not self.key_mean_init.item():
                self.key_mean.copy_(batch_mean)
                self.key_mean_init.fill_(True)
            else:
                m = self.cfg["key_mean_momentum"]
                self.key_mean.mul_(m).add_(batch_mean, alpha=1.0 - m)

    def project_query_centered(self, h):
        h_n = self.addr_ln(h.float())
        q_raw = h_n + self.query_delta(h_n)
        return F.normalize(q_raw - self.key_mean, dim=-1)

    def project_key_centered(self, h):
        h_n = self.addr_ln(h.float())
        k_raw = h_n + self.key_delta(h_n)
        return F.normalize(k_raw - self.key_mean, dim=-1)

    def project_val(self, h_sel, y_sel):
        e_y = F.normalize(F.embedding(y_sel, self.tok_emb_weight).float(), dim=-1)
        v_ctx = self.val_mlp(torch.cat([self.addr_ln(h_sel.float()), e_y], dim=-1))
        return self.val_ln(e_y + 0.5 * v_ctx)

    def retrieve_memory(self, h_base, bank, use_dense=False):
        with torch.amp.autocast("cuda", enabled=False):
            h_f = h_base.float()
            B, T, D = h_f.shape
            q = self.project_query_centered(h_f)

            sparse_cand = torch.zeros(B, T, dtype=torch.bool, device=h_f.device)
            dense_hit = torch.zeros(B, T, dtype=torch.bool, device=h_f.device)
            top_is_distractor = torch.zeros(B, T, dtype=torch.bool, device=h_f.device)

            best_sim = torch.full((B, T), -1e4, device=h_f.device)
            ret_val = torch.zeros(B, T, D, device=h_f.device)
            max_sim = torch.zeros(B, T, 1, device=h_f.device)
            sim_gap = torch.zeros(B, T, 1, device=h_f.device)

            best_sparse_sim_val = 0.0
            best_dense_sim_val = 0.0
            top_y = None
            attn_w = None
            dense_v_hat = None
            dense_conf = torch.zeros(B, T, device=h_f.device)

            has_sparse = bank is not None and bank.valid.any()
            if has_sparse:
                if self.training or bank.k_cached is None:
                    K = self.project_key_centered(bank.h_raw)
                    V = self.project_val(bank.h_raw, bank.y_ids)
                else:
                    K = bank.k_cached
                    V = bank.v_cached

                raw_sim = torch.bmm(q, K.transpose(1, 2))
                sim = raw_sim * bank.decay.unsqueeze(1)
                sim = sim.masked_fill(~bank.valid.unsqueeze(1), -1e4)

                top_k = min(self.cfg["top_k_retrieve"], K.size(1))
                top_sims, top_idx = torch.topk(sim, k=top_k, dim=-1)

                best_sim = top_sims[:, :, 0]
                second_sim = top_sims[:, :, 1] if top_k > 1 else torch.zeros_like(best_sim)
                best_sparse_sim_val = float(best_sim.max().item())
                sparse_cand = best_sim >= self.cfg["sparse_floor"]

                attn_w = F.softmax(top_sims * self.cfg["sparse_temp"], dim=-1)
                idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, -1, D)
                V_exp = V.unsqueeze(1).expand(-1, T, -1, -1)
                V_top = torch.gather(V_exp, 2, idx_exp)
                sparse_val = (attn_w.unsqueeze(-1) * V_top).sum(dim=2)

                y_exp = bank.y_ids.unsqueeze(1).expand(-1, T, -1)
                top_y = torch.gather(y_exp, 2, top_idx)

                best_idx = top_idx[:, :, 0]
                top_is_distractor = torch.gather(bank.is_distractor, 1, best_idx)

                ret_val = torch.where(sparse_cand.unsqueeze(-1), sparse_val, ret_val)
                max_sim = torch.where(sparse_cand.unsqueeze(-1), best_sim.unsqueeze(-1), max_sim)
                sim_gap = torch.where(
                    sparse_cand.unsqueeze(-1),
                    (best_sim - second_sim).clamp(min=0.0).unsqueeze(-1),
                    sim_gap,
                )

            if use_dense and bank is not None and bank.dense_protos is not None:
                d_sim = torch.matmul(q, bank.dense_protos.T)
                dk = min(2, d_sim.size(-1))
                d_top, _ = torch.topk(d_sim, k=dk, dim=-1)
                d_best = d_top[:, :, 0]
                d_second = d_top[:, :, 1] if dk > 1 else torch.zeros_like(d_best)
                best_dense_sim_val = float(d_best.max().item())

                dense_hit = (d_best >= self.cfg["dense_floor"]) & (
                    d_best > best_sim + self.cfg["dense_margin"]
                )

                if dense_hit.any():
                    dense_v_hat = self.dense_core(q)
                    dense_conf = dense_v_hat.norm(dim=-1).clamp(0.0, 1.0)
                    dense_val = self.val_ln(dense_v_hat)
                    ret_val = torch.where(dense_hit.unsqueeze(-1), dense_val, ret_val)
                    max_sim = torch.where(dense_hit.unsqueeze(-1), d_best.unsqueeze(-1), max_sim)
                    sim_gap = torch.where(
                        dense_hit.unsqueeze(-1),
                        (d_best - d_second).clamp(min=0.0).unsqueeze(-1),
                        sim_gap,
                    )

            sparse_hit = sparse_cand & (~dense_hit)
            any_hit = sparse_hit | dense_hit

            gate_in = torch.cat(
                [self.addr_ln(h_f).detach(), ret_val.detach(), max_sim.detach(), sim_gap.detach()],
                dim=-1,
            )
            gate_logits = self.verify_gate(gate_in).squeeze(-1)
            gate_prob = torch.sigmoid(gate_logits)

            eff_gate = gate_prob * any_hit.float()
            mem_delta = (eff_gate * self.mem_scale).unsqueeze(-1) * ret_val

            info = {
                "sparse_hit": sparse_hit,
                "dense_hit": dense_hit,
                "any_hit": any_hit,
                "gate_prob": gate_prob,
                "top_is_distractor": top_is_distractor,
                "top_y": top_y,
                "attn_w": attn_w,
                "dense_v_hat": dense_v_hat,
                "dense_conf": dense_conf,
                "max_sparse_sim": best_sparse_sim_val,
                "max_dense_sim": best_dense_sim_val,
            }
            return mem_delta.to(h_base.dtype), info

    def apply_reasoning_loops(self, h):
        B, T, D = h.shape
        u_thresh = self.cfg["uncertainty_thresh"]
        u_logit_first = None

        for loop_idx in range(self.cfg["max_loops"]):
            u_logit = self.uncertainty_head(h.detach().float()).squeeze(-1)
            if loop_idx == 0:
                u_logit_first = u_logit
            u_prob = torch.sigmoid(u_logit.detach())

            mask = torch.sigmoid((u_prob - u_thresh) * 12.0).unsqueeze(-1).to(h.dtype)
            if not self.training and mask.max().item() < 0.05:
                break

            l_emb = self.loop_emb.weight[loop_idx].view(1, 1, D).to(h.dtype)
            h_in = h + l_emb
            delta = self.reason_block(h_in) - h_in
            h = h + self.loop_scale.to(h.dtype) * mask * delta

        return h, u_logit_first

    def forward_train_fast(self, idx, targets, bank=None, use_memory=True, use_loops=True):
        h_base = self.encode_base(idx)
        self.update_key_mean(h_base)
        h = h_base

        mem_info = None
        if use_memory and bank is not None:
            mem_delta, mem_info = self.retrieve_memory(h, bank, use_dense=False)
            h = h + mem_delta

        u_logit = None
        if use_loops:
            h, u_logit = self.apply_reasoning_loops(h)

        logits = F.linear(h.to(self.lm_head_weight.dtype), self.lm_head_weight)
        with torch.amp.autocast("cuda", enabled=False):
            B, T, V = logits.shape
            ce_lm = F.cross_entropy(
                logits.float().reshape(-1, V), targets.reshape(-1), reduction="none"
            ).view(B, T)

            if mem_info is not None and mem_info["sparse_hit"].any() and mem_info["top_y"] is not None:
                p_lm_y = torch.exp(-ce_lm)
                lam_max = torch.sigmoid(self.lambda_logit) * self.cfg["lambda_cap"]
                lam_s = mem_info["sparse_hit"].float() * mem_info["gate_prob"] * lam_max
                match = (mem_info["top_y"] == targets.unsqueeze(-1)).float()
                p_sparse_y = (mem_info["attn_w"] * match).sum(dim=-1)
                p_final_y = (1.0 - lam_s) * p_lm_y + lam_s * p_sparse_y
                tok_loss = -torch.log(p_final_y.clamp(min=1e-9))
            else:
                tok_loss = ce_lm

            u_loss = torch.tensor(0.0, device=idx.device)
            if u_logit is not None:
                u_target = (1.0 - torch.exp(-ce_lm.detach())).clamp(0.0, 1.0)
                u_loss = F.binary_cross_entropy_with_logits(u_logit, u_target)

        return tok_loss, u_loss, h_base, mem_info

    @torch.no_grad()
    def forward_eval(
        self, idx, bank=None, use_memory=True, use_loops=True, use_dense=False,
        last_only=False, dense_lam=0.25
    ):
        h_base = self.encode_base(idx)
        h = h_base

        mem_info = None
        if use_memory and bank is not None:
            mem_delta, mem_info = self.retrieve_memory(h, bank, use_dense=use_dense)
            h = h + mem_delta

        if use_loops:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                h, _ = self.apply_reasoning_loops(h)

        h_out = h[:, -1:, :] if last_only else h
        logits = F.linear(h_out.to(self.lm_head_weight.dtype), self.lm_head_weight).float()

        if mem_info is not None and mem_info["any_hit"].any():
            P_lm = F.softmax(logits, dim=-1)
            lam_max = torch.sigmoid(self.lambda_logit) * self.cfg["lambda_cap"]

            sl = slice(-1, None) if last_only else slice(None)
            gp = mem_info["gate_prob"][:, sl]
            s_hit = mem_info["sparse_hit"][:, sl]
            d_hit = mem_info["dense_hit"][:, sl]
            d_conf = mem_info["dense_conf"][:, sl]

            lam_s = s_hit.float() * gp * lam_max
            lam_d = d_hit.float() * (d_conf ** 2) * dense_lam
            lam_tot = (lam_s + lam_d).clamp(max=0.80).unsqueeze(-1)

            P_final = (1.0 - lam_tot) * P_lm

            if s_hit.any() and mem_info["top_y"] is not None:
                P_sparse = torch.zeros_like(P_lm)
                P_sparse.scatter_add_(2, mem_info["top_y"][:, sl], mem_info["attn_w"][:, sl])
                P_final = P_final + lam_s.unsqueeze(-1) * P_sparse

            if d_hit.any() and mem_info["dense_v_hat"] is not None:
                E_norm = F.normalize(self.tok_emb_weight.float(), dim=-1)
                v_norm = F.normalize(mem_info["dense_v_hat"][:, sl], dim=-1)
                d_scores = torch.matmul(v_norm, E_norm.T)
                dk_v = self.cfg["dense_top_k_vocab"]
                d_top_s, d_top_idx = torch.topk(d_scores, k=dk_v, dim=-1)
                d_top_p = F.softmax(d_top_s * self.cfg["dense_temp"], dim=-1)
                P_dense = torch.zeros_like(P_lm)
                P_dense.scatter_add_(2, d_top_idx, d_top_p)
                P_final = P_final + lam_d.unsqueeze(-1) * P_dense

            log_probs = torch.log(P_final.clamp(min=1e-9))
        else:
            log_probs = F.log_softmax(logits, dim=-1)

        return log_probs, h_base, mem_info

    @torch.no_grad()
    def select_surprise_from_loss(self, tok_loss, targets, skip_mask):
        q_val = torch.quantile(tok_loss, self.cfg["surprise_percentile"], dim=-1, keepdim=True)
        thresh = torch.maximum(q_val, torch.full_like(q_val, self.cfg["min_write_loss"]))
        return (tok_loss >= thresh) & (~skip_mask[targets])

    def sleep_consolidate(self, bank):
        """Offline Sleep with True Uniform Reservoir Sampling (Algorithm R)."""
        assert bank.B == 1
        valid_idx = torch.nonzero(bank.valid[0], as_tuple=False).squeeze(-1)
        n_valid = valid_idx.numel()
        if n_valid < 16:
            return

        ages = bank.age[0, valid_idx]
        n_evict = max(8, int(n_valid * self.cfg["sleep_evict_ratio"]))
        _, oldest_order = torch.topk(ages, k=n_evict, largest=True)
        evict_idx = valid_idx[oldest_order]

        with torch.no_grad():
            h_evict = bank.h_raw[0, evict_idx]
            y_evict = bank.y_ids[0, evict_idx]
            k_centered = self.project_key_centered(h_evict)
            e_tgt = F.normalize(F.embedding(y_evict, self.tok_emb_weight).float(), dim=-1)

            if bank.dense_protos is None:
                bank.dense_protos = k_centered.clone()
            else:
                bank.dense_protos = torch.cat([bank.dense_protos, k_centered], dim=0)
                if bank.dense_protos.size(0) > self.cfg["dense_proto_cap"]:
                    bank.dense_protos = bank.dense_protos[-self.cfg["dense_proto_cap"]:]

            cap = self.cfg["replay_cap"]
            if bank.replay_k is None:
                bank.replay_k = k_centered[:cap].clone()
                bank.replay_e = e_tgt[:cap].clone()
                bank.replay_seen = k_centered.size(0)
            else:
                for i in range(k_centered.size(0)):
                    bank.replay_seen += 1
                    if bank.replay_k.size(0) < cap:
                        bank.replay_k = torch.cat([bank.replay_k, k_centered[i:i+1]], dim=0)
                        bank.replay_e = torch.cat([bank.replay_e, e_tgt[i:i+1]], dim=0)
                    else:
                        j = random.randint(0, bank.replay_seen - 1)
                        if j < cap:
                            bank.replay_k[j] = k_centered[i]
                            bank.replay_e[j] = e_tgt[i]

            train_k = torch.cat([bank.replay_k, k_centered], dim=0)
            train_e = torch.cat([bank.replay_e, e_tgt], dim=0)

            bank.valid[0, evict_idx] = False
            bank.age[0, evict_idx] = 0
            bank.decay[0, evict_idx] = 1.0

        opt = torch.optim.Adam(self.dense_core.parameters(), lr=self.cfg["sleep_lr"])
        self.dense_core.train()
        n_pos = train_k.size(0)
        D = self.cfg["d_model"]

        for _ in range(self.cfg["sleep_steps"]):
            opt.zero_grad(set_to_none=True)
            pred_e = self.dense_core(train_k)
            loss_pos = F.mse_loss(pred_e, train_e) + 1.0 * (
                1.0 - F.cosine_similarity(pred_e, train_e, dim=-1).mean()
            )
            k_neg = F.normalize(torch.randn(n_pos, D, device=train_k.device), dim=-1)
            pred_neg = self.dense_core(k_neg)
            loss_neg = (pred_neg ** 2).mean()
            (loss_pos + loss_neg).backward()
            opt.step()

        self.dense_core.eval()
        bank.sleep_count += 1
