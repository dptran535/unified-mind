# ==============================================================================
# Unified Mind Architecture — v24 Final 3-Seed Benchmark Suite (Seeds 42, 43, 44)
# Backbone: Frozen Qwen2.5-1.5B-Instruct (FP16, shared across seeds)
# Includes:
#   - True Uniform Reservoir Sampling (Algorithm R) in Offline Sleep
#   - Calibrated 1536-D Dense Floor (0.55) + Autocast FP16 Eval
#   - Exact First-Token BPE QA Matching (fair across Base, RAG, Unified Mind)
#   - Auto-loads Seed 42 checkpoint if present; trains Seeds 43 & 44
#   - Outputs publication-ready 3-seed (mean +/- std) tables
# ==============================================================================

import gc
import math
import os
import random
import re
import statistics
import sys
import time
import urllib.request
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset as hf_load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from unified_mind import (
    KNNLMBaseline,
    NeuralMemoryBank,
    UnifiedMindGraftedQwen,
)

# ------------------------------------------------------------------------------
# 1. Global Setup & Configuration
# ------------------------------------------------------------------------------
SEEDS = [42, 43, 44]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


print(f"Initializing Unified Mind v24 3-Seed Suite on {DEVICE} | Backbone: {MODEL_ID}")
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)

print("Loading shared frozen FP16 Qwen2.5-1.5B-Instruct backbone...")
SHARED_BACKBONE = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16
).to(DEVICE)
for p in SHARED_BACKBONE.parameters():
    p.requires_grad = False
SHARED_BACKBONE.eval()
EMB_VOCAB = SHARED_BACKBONE.lm_head.weight.size(0)

CFG = {
    "backbone_name": MODEL_ID,
    "vocab_size": EMB_VOCAB,
    "d_model": 1536,
    "n_heads": 12,
    "d_ff_organ": 2048,
    "window_size": 128,
    "dropout": 0.1,
    # System 2 Adaptive Compute
    "max_loops": 2,
    "uncertainty_thresh": 0.70,
    "loop_dropout_prob": 0.20,
    "u_head_loss_weight": 0.10,
    # Neural Cache
    "train_cache_slots": 256,
    "eval_cache_slots": 512,
    "sparse_floor": 0.45,
    "key_mean_momentum": 0.98,
    "surprise_percentile": 0.75,
    "min_write_loss": 2.5,
    "cache_decay": 0.997,
    "top_k_retrieve": 8,
    "sparse_temp": 14.0,
    "lambda_cap": 0.45,
    # Distractor Calibration
    "distractor_chunks": 2,
    "distractor_pen_weight": 0.08,
    # Offline Sleep Consolidation (Calibrated for 1536-D + Uniform Reservoir)
    "sleep_trigger_ratio": 0.75,
    "sleep_evict_ratio": 0.50,
    "sleep_steps": 80,
    "sleep_lr": 1.5e-3,
    "dense_floor": 0.55,
    "dense_margin": 0.02,
    "dense_top_k_vocab": 32,
    "dense_temp": 24.0,
    "dense_proto_cap": 16384,
    "replay_cap": 2048,
    "dense_lam_ppl": 0.25,
    "dense_lam_qa": 0.55,
    # Organ-Only Training
    "train_corpus_tokens": 1_000_000,
    "batch_size": 4,
    "chunks_per_stream": 4,
    "train_steps": 300,
    "lr_max": 1.0e-3,
    "lr_min": 1.0e-4,
    "weight_decay": 0.02,
    "grad_clip": 1.0,
}


# ------------------------------------------------------------------------------
# 2. Data Pipeline
# ------------------------------------------------------------------------------
def load_fineweb_train(target_tokens, emb_vocab):
    print(f"Streaming ~{target_tokens:,} tokens from HuggingFaceFW/fineweb-edu...")
    ds = hf_load_dataset(
        "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
    )
    buf = []
    t0 = time.time()
    eos_id = TOKENIZER.eos_token_id
    for row in ds:
        buf.extend(TOKENIZER.encode(row["text"], add_special_tokens=False))
        buf.append(eos_id)
        if len(buf) >= target_tokens:
            break
    tensor = torch.tensor(buf[:target_tokens], dtype=torch.long)

    counts = Counter(buf[:200_000])
    top_stop_ids = [tid for tid, _ in counts.most_common(150)]
    top_50_ids = set(top_stop_ids[:50])

    stop_mask = torch.zeros(emb_vocab, dtype=torch.bool)
    stop_mask[top_stop_ids] = True
    skip_write_mask = torch.zeros(emb_vocab, dtype=torch.bool)
    for tid in top_50_ids:
        skip_write_mask[tid] = True
    skip_write_mask[eos_id] = True

    print(f"Loaded {len(tensor):,} FineWeb-Edu tokens in {time.time()-t0:.1f}s")
    return tensor, stop_mask.to(DEVICE), skip_write_mask.to(DEVICE)


BOOKS = [
    ("MonteCristo", "https://www.gutenberg.org/cache/epub/1184/pg1184.txt"),
    ("Sherlock", "https://www.gutenberg.org/cache/epub/1661/pg1661.txt"),
    ("PridePrejudice", "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"),
]
DATA_DIR = "./gutenberg_v24"
os.makedirs(DATA_DIR, exist_ok=True)


def load_full_book(name, url):
    path = os.path.join(DATA_DIR, f"{name}.txt")
    if not os.path.exists(path):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        with open(path, "w", encoding="utf-8") as f:
            f.write(raw)
    else:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

    start_m = re.search(r"\*\*\*\s*START OF (THIS|THE) PROJECT GUTENBERG.*?\*\*\*", raw, re.I)
    end_m = re.search(r"\*\*\*\s*END OF (THIS|THE) PROJECT GUTENBERG.*?\*\*\*", raw, re.I)
    if start_m:
        raw = raw[start_m.end():]
    if end_m:
        raw = raw[:end_m.start()]
    ids = TOKENIZER.encode(raw.strip(), add_special_tokens=False)
    return torch.tensor(ids, dtype=torch.long)


train_data, STOP_MASK, SKIP_WRITE_MASK = load_fineweb_train(CFG["train_corpus_tokens"], EMB_VOCAB)
full_mc = load_full_book(*BOOKS[0])
full_sh = load_full_book(*BOOKS[1])
full_pp = load_full_book(*BOOKS[2])


# ------------------------------------------------------------------------------
# 3. Training & Deterministic Baselines
# ------------------------------------------------------------------------------
def sample_streams(data_tensor, batch_size, chunks_per_stream, window_size):
    stream_len = chunks_per_stream * window_size + 1
    max_start = len(data_tensor) - stream_len - 1
    starts = torch.randint(0, max_start, (batch_size,))
    xs, ys = [], []
    for s in starts:
        seq = data_tensor[s : s + stream_len]
        xs.append(seq[:-1].view(chunks_per_stream, window_size))
        ys.append(seq[1:].view(chunks_per_stream, window_size))
    return torch.stack(xs).to(DEVICE), torch.stack(ys).to(DEVICE)


def train_grafted_qwen(model, train_data, seed):
    model.to(DEVICE).train()
    model.backbone.eval()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        trainable_params, lr=CFG["lr_max"], weight_decay=CFG["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=CFG["train_steps"], eta_min=CFG["lr_min"]
    )
    scaler = torch.amp.GradScaler("cuda")
    bank = NeuralMemoryBank(
        CFG["batch_size"], CFG["train_cache_slots"], CFG["d_model"], DEVICE
    )
    t0 = time.time()

    for step in range(1, CFG["train_steps"] + 1):
        bank.reset()
        xs, ys = sample_streams(
            train_data, CFG["batch_size"], CFG["chunks_per_stream"], CFG["window_size"]
        )
        dx, dy = sample_streams(
            train_data, CFG["batch_size"], CFG["distractor_chunks"], CFG["window_size"]
        )

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for dc in range(CFG["distractor_chunks"]):
                d_loss, _, d_h, _ = model.forward_train_fast(
                    dx[:, dc], dy[:, dc], bank=None, use_memory=False, use_loops=False
                )
                d_mask = model.select_surprise_from_loss(d_loss, dy[:, dc], SKIP_WRITE_MASK)
                bank.write_batch(d_h, dy[:, dc], d_mask, is_distractor=True)
                bank.step_decay(CFG["cache_decay"])

        opt.zero_grad(set_to_none=True)
        total_lm_loss = 0.0
        step_hit_pct = 0.0
        step_max_sim = 0.0
        use_loops_now = random.random() > CFG["loop_dropout_prob"]

        for c in range(CFG["chunks_per_stream"]):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                tok_loss, u_loss, h_base, mem_info = model.forward_train_fast(
                    xs[:, c], ys[:, c], bank=bank, use_memory=True, use_loops=use_loops_now
                )
                lm_loss = tok_loss.mean()

                d_pen = torch.tensor(0.0, device=DEVICE)
                if mem_info is not None:
                    hit_mask = mem_info["sparse_hit"]
                    step_hit_pct += 100.0 * hit_mask.float().mean().item() / CFG["chunks_per_stream"]
                    step_max_sim = max(step_max_sim, mem_info["max_sparse_sim"])
                    dist_hits = hit_mask & mem_info["top_is_distractor"]
                    if dist_hits.any():
                        d_pen = (mem_info["gate_prob"][dist_hits] ** 2).mean()

                chunk_loss = (
                    lm_loss
                    + CFG["distractor_pen_weight"] * d_pen
                    + CFG["u_head_loss_weight"] * u_loss
                ) / CFG["chunks_per_stream"]

            scaler.scale(chunk_loss).backward()
            total_lm_loss += lm_loss.item() / CFG["chunks_per_stream"]

            with torch.no_grad():
                w_mask = model.select_surprise_from_loss(tok_loss.detach(), ys[:, c], SKIP_WRITE_MASK)
                bank.write_batch(h_base, ys[:, c], w_mask, is_distractor=False)
                bank.step_decay(CFG["cache_decay"])

        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(trainable_params, CFG["grad_clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % 150 == 0 or step == 1:
            lam_val = torch.sigmoid(model.lambda_logit).item() * CFG["lambda_cap"]
            print(
                f"  [Seed {seed}] Step {step:3d}/{CFG['train_steps']} | "
                f"LM: {total_lm_loss:.4f} | Hit: {step_hit_pct:4.1f}% (MaxSim:{step_max_sim:.2f}) | "
                f"LamMax: {lam_val:.3f} | {time.time()-t0:.1f}s"
            )


def make_contiguous_chunks(data_tensor, n_chunks, window_size, start_offset=0):
    need = n_chunks * window_size + 1
    seg = data_tensor[start_offset : start_offset + need]
    x = seg[:-1].view(n_chunks, window_size).to(DEVICE)
    y = seg[1:].view(n_chunks, window_size).to(DEVICE)
    return x, y


# Pre-build Benchmark 1 tensors once
W = CFG["window_size"]
B1_LOAD_X, B1_LOAD_Y = make_contiguous_chunks(full_mc, 40, W, 10_000)
B1_PROBE_X, B1_PROBE_Y = make_contiguous_chunks(full_mc, 20, W, 10_000 + 40 * W)
B2_X, B2_Y = make_contiguous_chunks(full_sh, 117, W, 0)
B3_X, B3_Y = make_contiguous_chunks(full_pp, 117, W, 0)
INTERF_X = torch.cat([B2_X, B3_X], dim=0)
INTERF_Y = torch.cat([B2_Y, B3_Y], dim=0)

INTERF_IDS = set(INTERF_X.reshape(-1).tolist()) | set(INTERF_Y.reshape(-1).tolist())
EXCL_MASK = torch.zeros_like(B1_PROBE_Y, dtype=torch.bool)
for r in range(B1_PROBE_Y.size(0)):
    for c in range(B1_PROBE_Y.size(1)):
        tid = int(B1_PROBE_Y[r, c].item())
        if (not STOP_MASK[tid].item()) and tid not in INTERF_IDS:
            EXCL_MASK[r, c] = True

QA_FACTS = [
    ("The lead architect of Project Helios is Dr. Vance.", "The lead architect of Project Helios is Dr.", "Vance"),
    ("The secret vault in Zurich is guarded by Commander Kestrel.", "The secret vault in Zurich is guarded by Commander", "Kestrel"),
    ("The access code for the Tokyo laboratory is Sapphire.", "The access code for the Tokyo laboratory is", "Sapphire"),
    ("The chief navigator aboard the starship Hyperion is Captain Mercer.", "The chief navigator aboard the starship Hyperion is Captain", "Mercer"),
    ("The rare mineral discovered beneath Europa is called Zephyrite.", "The rare mineral discovered beneath Europa is called", "Zephyrite"),
    ("The director of the Nordic Fusion Institute is Professor Lindqvist.", "The director of the Nordic Fusion Institute is Professor", "Lindqvist"),
    ("The encrypted archive in Geneva is unlocked using the Obsidian Key.", "The encrypted archive in Geneva is unlocked using the", "Obsidian"),
    ("The experimental reactor in Reykjavik runs on Helium-7.", "The experimental reactor in Reykjavik runs on", "Helium"),
    ("The covert communications relay is hidden inside Mount Erebus.", "The covert communications relay is hidden inside Mount", "Erebus"),
    ("The founder of the Meridian Syndicate is Lady Ashford.", "The founder of the Meridian Syndicate is Lady", "Ashford"),
]
BRIEFING_TEXT = " ".join([f"{fact} Note: {fact}" for fact, _, _ in QA_FACTS])
DISTRACTOR_TEXT = TOKENIZER.decode(full_sh[:5000].tolist())


def is_token_match(pred_id, answer):
    """Fair exact first-token BPE match (handles 1-char first tokens like ' K' for 'Kestrel')."""
    ans_id = TOKENIZER.encode(" " + answer, add_special_tokens=False)[0]
    if pred_id == ans_id:
        return True
    pred_str = TOKENIZER.decode([pred_id]).strip().lower()
    ans_tok_str = TOKENIZER.decode([ans_id]).strip().lower()
    if pred_str == ans_tok_str and len(pred_str) >= 1:
        return True
    return len(pred_str) >= 2 and answer.lower().startswith(pred_str)


@torch.no_grad()
def run_deterministic_baselines():
    print("\n=== Running Deterministic Baselines (Base Qwen, Bounded/Unbounded kNN-LM, Standard RAG) ===")
    # 1. Base Qwen2.5-1.5B (Benchmark 1)
    ls, cnt = 0.0, 0
    for c in range(B1_PROBE_X.size(0)):
        em = EXCL_MASK[c:c+1]
        if not em.any():
            continue
        h = SHARED_BACKBONE.model(input_ids=B1_PROBE_X[c:c+1], use_cache=False).last_hidden_state
        logits = F.linear(h.to(SHARED_BACKBONE.lm_head.weight.dtype), SHARED_BACKBONE.lm_head.weight).float()
        tl = F.cross_entropy(logits.reshape(-1, EMB_VOCAB), B1_PROBE_Y[c:c+1].reshape(-1), reduction="none").view_as(em)
        ls += tl[em].sum().item()
        cnt += em.sum().item()
    base_ppl = math.exp(ls / max(cnt, 1))

    # 2 & 3. Bounded & Unbounded kNN-LM (Benchmark 1)
    def eval_knn(max_slots):
        knn = KNNLMBaseline(max_slots=max_slots, lam=0.25)
        for c in range(B1_LOAD_X.size(0)):
            h = SHARED_BACKBONE.model(input_ids=B1_LOAD_X[c:c+1], use_cache=False).last_hidden_state
            knn.add(h, B1_LOAD_Y[c:c+1])
        ls, cnt = 0.0, 0
        for c in range(B1_PROBE_X.size(0)):
            em = EXCL_MASK[c:c+1]
            if em.any():
                tl = knn.eval_chunk(SHARED_BACKBONE, B1_PROBE_X[c:c+1], B1_PROBE_Y[c:c+1])
                ls += tl[em].sum().item()
                cnt += em.sum().item()
        p_imm = math.exp(ls / max(cnt, 1))
        for c in range(INTERF_X.size(0)):
            h = SHARED_BACKBONE.model(input_ids=INTERF_X[c:c+1], use_cache=False).last_hidden_state
            knn.add(h, INTERF_Y[c:c+1])
        ls, cnt = 0.0, 0
        for c in range(B1_PROBE_X.size(0)):
            em = EXCL_MASK[c:c+1]
            if em.any():
                tl = knn.eval_chunk(SHARED_BACKBONE, B1_PROBE_X[c:c+1], B1_PROBE_Y[c:c+1])
                ls += tl[em].sum().item()
                cnt += em.sum().item()
        p_post = math.exp(ls / max(cnt, 1))
        return p_imm, p_post, sum(k.size(0) for k in knn.keys)

    knn_b = eval_knn(512)
    knn_u = eval_knn(None)

    # 4. Base Qwen & Standard RAG (Benchmark 2 — CPU embedder keeps GPU VRAM free!)
    embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    all_words = (BRIEFING_TEXT + " " + DISTRACTOR_TEXT).split()
    rag_chunks = [" ".join(all_words[i : i + 64]) for i in range(0, len(all_words), 64)]
    rag_embs = embedder.encode(rag_chunks, convert_to_tensor=True, normalize_embeddings=True)

    base_em, rag_em = 0, 0
    base_target_probs = []
    for _, prompt, answer in QA_FACTS:
        ans_id = TOKENIZER.encode(" " + answer, add_special_tokens=False)[0]
        p_ids = torch.tensor(TOKENIZER.encode(prompt, add_special_tokens=False)[-W:], device=DEVICE).unsqueeze(0)
        h = SHARED_BACKBONE.model(input_ids=p_ids, use_cache=False).last_hidden_state[:, -1:, :]
        logits = F.linear(h.to(SHARED_BACKBONE.lm_head.weight.dtype), SHARED_BACKBONE.lm_head.weight).float()
        probs = F.softmax(logits[0, -1], dim=-1)
        base_target_probs.append(probs[ans_id].item())
        if is_token_match(int(probs.argmax().item()), answer):
            base_em += 1

        q_emb = embedder.encode(prompt, convert_to_tensor=True, normalize_embeddings=True)
        best_chunk = rag_chunks[int(torch.matmul(rag_embs, q_emb).argmax().item())]
        rag_prompt = f"Context: {best_chunk}\n{prompt}"
        r_ids = torch.tensor(TOKENIZER.encode(rag_prompt, add_special_tokens=False)[-256:], device=DEVICE).unsqueeze(0)
        h_r = SHARED_BACKBONE.model(input_ids=r_ids, use_cache=False).last_hidden_state[:, -1:, :]
        logits_r = F.linear(h_r.to(SHARED_BACKBONE.lm_head.weight.dtype), SHARED_BACKBONE.lm_head.weight).float()
        if is_token_match(int(logits_r[0, -1].argmax().item()), answer):
            rag_em += 1

    print(f"Baselines done | Base PPL: {base_ppl:.2f} | Bounded kNN: {knn_b[1]:.2f} | Unbounded kNN: {knn_u[1]:.2f} | RAG QA: {rag_em}/10")
    return {
        "base_ppl": base_ppl,
        "knn_b": knn_b,
        "knn_u": knn_u,
        "base_em": base_em,
        "rag_em": rag_em,
        "base_target_probs": base_target_probs,
    }


@torch.no_grad()
def eval_unified_seed(model, dense_init, base_target_probs):
    # --- Benchmark 1: 30k Interference ---
    def probe_uni(bank, use_dense):
        ls, cnt = 0.0, 0
        for c in range(B1_PROBE_X.size(0)):
            em = EXCL_MASK[c:c+1]
            if not em.any():
                continue
            lp, _, _ = model.forward_eval(
                B1_PROBE_X[c:c+1], bank=bank, use_memory=True, use_loops=True,
                use_dense=use_dense, dense_lam=CFG["dense_lam_ppl"]
            )
            tl = F.nll_loss(lp.reshape(-1, EMB_VOCAB), B1_PROBE_Y[c:c+1].reshape(-1), reduction="none").view_as(em)
            ls += tl[em].sum().item()
            cnt += em.sum().item()
        return math.exp(ls / max(cnt, 1))

    def stream_uni(bank, sx, sy, use_sleep):
        for c in range(sx.size(0)):
            xc, yc = sx[c:c+1], sy[c:c+1]
            lp, h_base, _ = model.forward_eval(
                xc, bank=bank, use_memory=True, use_loops=True,
                use_dense=use_sleep, dense_lam=CFG["dense_lam_ppl"]
            )
            tl = F.nll_loss(lp.reshape(-1, EMB_VOCAB), yc.reshape(-1), reduction="none").view_as(yc)
            w_mask = model.select_surprise_from_loss(tl, yc, SKIP_WRITE_MASK)
            bank.write_batch(h_base, yc, w_mask, is_distractor=False, model=model)
            bank.step_decay(CFG["cache_decay"])
            if use_sleep and bank.occupancy(0) >= CFG["sleep_trigger_ratio"]:
                with torch.enable_grad():
                    model.sleep_consolidate(bank)

    bank_ns = NeuralMemoryBank(1, 512, CFG["d_model"], DEVICE)
    stream_uni(bank_ns, B1_LOAD_X, B1_LOAD_Y, use_sleep=False)
    ns_imm = probe_uni(bank_ns, use_dense=False)
    stream_uni(bank_ns, INTERF_X, INTERF_Y, use_sleep=False)
    ns_post = probe_uni(bank_ns, use_dense=False)

    model.dense_core.load_state_dict(dense_init)
    bank_sl = NeuralMemoryBank(1, 512, CFG["d_model"], DEVICE)
    stream_uni(bank_sl, B1_LOAD_X, B1_LOAD_Y, use_sleep=True)
    sl_imm = probe_uni(bank_sl, use_dense=True)
    stream_uni(bank_sl, INTERF_X, INTERF_Y, use_sleep=True)
    sl_post = probe_uni(bank_sl, use_dense=True)
    b1_sleeps = bank_sl.sleep_count

    # --- Benchmark 2: 10-Fact QA ---
    model.dense_core.load_state_dict(dense_init)
    bank_qa = NeuralMemoryBank(1, 128, CFG["d_model"], DEVICE)

    def stream_qa(txt):
        ids = TOKENIZER.encode(txt, add_special_tokens=False)
        pos = 0
        while pos < len(ids) - 1:
            end = min(pos + W + 1, len(ids))
            ch = torch.tensor(ids[pos:end], dtype=torch.long, device=DEVICE)
            xc, yc = ch[:-1].unsqueeze(0), ch[1:].unsqueeze(0)
            lp, h_base, _ = model.forward_eval(
                xc, bank=bank_qa, use_memory=True, use_loops=True,
                use_dense=True, dense_lam=CFG["dense_lam_qa"]
            )
            tl = F.nll_loss(lp.reshape(-1, EMB_VOCAB), yc.reshape(-1), reduction="none").view_as(yc)
            w_mask = model.select_surprise_from_loss(tl, yc, SKIP_WRITE_MASK)
            bank_qa.write_batch(h_base, yc, w_mask, is_distractor=False, model=model)
            bank_qa.step_decay(CFG["cache_decay"])
            if bank_qa.occupancy(0) >= CFG["sleep_trigger_ratio"]:
                with torch.enable_grad():
                    model.sleep_consolidate(bank_qa)
            pos = end - 1

    stream_qa(BRIEFING_TEXT)
    stream_qa(DISTRACTOR_TEXT)

    qa_em, pure_dense_em = 0, 0
    lifts = []
    E_norm = F.normalize(model.tok_emb_weight.float(), dim=-1)

    for idx_f, (_, prompt, answer) in enumerate(QA_FACTS):
        ans_id = TOKENIZER.encode(" " + answer, add_special_tokens=False)[0]
        p_ids = torch.tensor(TOKENIZER.encode(prompt, add_special_tokens=False)[-W:], device=DEVICE).unsqueeze(0)
        lp_u, h_u, _ = model.forward_eval(
            p_ids, bank=bank_qa, use_memory=True, use_loops=True,
            use_dense=True, last_only=True, dense_lam=CFG["dense_lam_qa"]
        )
        if is_token_match(int(lp_u[0, -1].argmax().item()), answer):
            qa_em += 1

        q = model.project_query_centered(h_u[:, -1:, :])
        v_hat = model.dense_core(q)
        d_top1_id = int(torch.matmul(F.normalize(v_hat, dim=-1), E_norm.T).argmax().item())
        if is_token_match(d_top1_id, answer):
            pure_dense_em += 1

        p_u = lp_u[0, -1, ans_id].exp().item()
        lifts.append(p_u / max(base_target_probs[idx_f], 1e-9))

    return {
        "ns_imm": ns_imm,
        "ns_post": ns_post,
        "sl_imm": sl_imm,
        "sl_post": sl_post,
        "b1_sleeps": b1_sleeps,
        "qa_em": qa_em,
        "pure_dense_em": pure_dense_em,
        "qa_med_lift": sorted(lifts)[len(lifts) // 2],
        "qa_sleeps": bank_qa.sleep_count,
    }


def fmt_ms(vals, decimals=2):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.{decimals}f} +/- {s:.{decimals}f}"


# ------------------------------------------------------------------------------
# 4. Execute 3-Seed Suite & Print Final Summary Tables
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    base = run_deterministic_baselines()
    seed_results = []

    for seed in SEEDS:
        print(f"\n{'='*80}\nRUNNING SEED {seed}\n{'='*80}")
        set_seed(seed)
        model = UnifiedMindGraftedQwen(CFG, SHARED_BACKBONE).to(DEVICE)
        ckpt_path = f"unified_mind_v24_qwen15b_seed{seed}.pt"

        if os.path.exists(ckpt_path):
            print(f"Found existing checkpoint '{ckpt_path}' — loading organs (skipping retrain).")
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ckpt["organ_state"], strict=False)
        else:
            set_seed(seed + 1)
            train_grafted_qwen(model, train_data, seed)
            organ_state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}
            torch.save(
                {"seed": seed, "cfg": CFG, "organ_state": organ_state},
                ckpt_path,
            )
            print(f"Saved organs to: {ckpt_path}")

        model.eval()
        dense_init = {k: v.clone() for k, v in model.dense_core.state_dict().items()}
        set_seed(seed + 100)
        res = eval_unified_seed(model, dense_init, base["base_target_probs"])
        seed_results.append(res)

        print(
            f"[Seed {seed} Done] NoSleep: {res['ns_imm']:.2f}->{res['ns_post']:.2f} | "
            f"Full+Sleep: {res['sl_imm']:.2f}->{res['sl_post']:.2f} ({res['b1_sleeps']} sleeps) | "
            f"QA EM: {res['qa_em']}/10 (PureDense: {res['pure_dense_em']}/10, MedLift: {res['qa_med_lift']:.1f}x)"
        )

        del model, dense_init
        gc.collect()
        torch.cuda.empty_cache()

    # Final 3-Seed Publication Tables
    knn_b_mem = f"O(1) {base['knn_b'][2]} slots"
    knn_u_mem = f"O(N) {base['knn_u'][2]:,} slots"
    base_em_str = f"{base['base_em']}/10"
    rag_em_str = f"{base['rag_em']}/10"

    print("\n" + "=" * 108)
    print(f"FINAL 3-SEED BENCHMARK 1 (Seeds {SEEDS}): 30,000-TOKEN INTERFERENCE ON QWEN2.5-1.5B-INSTRUCT ({int(EXCL_MASK.sum().item())} Probe Tokens)")
    print("=" * 108)
    print(f"{'System':<36} | {'Imm PPL':>18} | {'Post-30k PPL':>18} | {'Memory Footprint':>18}")
    print("-" * 108)
    print(f"{'1. Frozen Qwen2.5-1.5B (128w)':<36} | {base['base_ppl']:>18.2f} | {base['base_ppl']:>18.2f} | {'O(1) 0 slots':>18}")
    print(f"{'2. Bounded kNN-LM (512 slots)':<36} | {base['knn_b'][0]:>18.2f} | {base['knn_b'][1]:>18.2f} | {knn_b_mem:>18}")
    print(f"{'3. Unbounded kNN-LM (O(N) Oracle)':<36} | {base['knn_u'][0]:>18.2f} | {base['knn_u'][1]:>18.2f} | {knn_u_mem:>18}")
    print(f"{'4. Unified Mind v24 (No Sleep)':<36} | {fmt_ms([r['ns_imm'] for r in seed_results]):>18} | {fmt_ms([r['ns_post'] for r in seed_results]):>18} | {'O(1) 512 slots':>18}")
    print(f"{'5. Unified Mind v24 (Full + Sleep)':<36} | {fmt_ms([r['sl_imm'] for r in seed_results]):>18} | {fmt_ms([r['sl_post'] for r in seed_results]):>18} | {'O(1) 512+Dense':>18}")
    print("=" * 108)

    print("\n" + "=" * 100)
    print(f"FINAL 3-SEED BENCHMARK 2 (Seeds {SEEDS}): 10-FACT POST-INTERFERENCE QA (5k Distractor Flood)")
    print("=" * 100)
    print(f"{'System':<40} | {'Exact Match (/10)':>20} | {'Extra Encoder':>16}")
    print("-" * 100)
    print(f"{'1. Frozen Qwen2.5-1.5B (No Memory)':<40} | {base_em_str:>20} | {'None':>16}")
    print(f"{'2. Standard RAG (all-MiniLM + Top-1)':<40} | {rag_em_str:>20} | {'External +22M':>16}")
    print(f"{'3. Unified Mind v24 (Full + Sleep)':<40} | {fmt_ms([r['qa_em'] for r in seed_results], 1):>20} | {'None (Native)':>16}")
    print(f"{'   (Pure Dense Core Top-1 Recall)':<40} | {fmt_ms([r['pure_dense_em'] for r in seed_results], 1):>20} | {'Internal MLP':>16}")
    print(f"Median Target Probability Lift (mean +/- std): {fmt_ms([r['qa_med_lift'] for r in seed_results], 1)}x")
    print("=" * 100)
