# Unified Mind: Native Continual Memory, Adaptive Compute & Offline Sleep Consolidation

A self-contained Transformer architecture integrating four native organs into a **constant-window ($W=128$) streaming loop**—achieving $\mathcal{O}(1)$-VRAM continual learning across 100,000+ tokens without external RAG or unbounded KV-caches.

## Architecture (The Four Organs)
1. **EMA-Centered Sparse Neural Cache:** Residual-identity Q/K addressing with bounded probability-space interpolation.
2. **Surprise-Gated Online Writing & Verification Gate:** Writes only top-25% high-loss content tokens; distractor-calibrated gate rejects cross-document collisions.
3. **Uncertainty-Driven System-2 Loops:** $\mathcal{O}(D)$ uncertainty head conditionally triggers iterative residual reasoning blocks.
4. **Offline "Sleep" Consolidation:** When the bounded sparse cache hits 75% capacity, the oldest 50% of slots are distilled into a zero-safe Dense Semantic Core MLP using uniform reservoir replay (Algorithm R) and negative sampling, then evicted.

## Key Results

### 1. 100,000-Token $\mathcal{O}(1)$-VRAM Stream (Grafted GPT-2 124M)
| Configuration | 20k PPL | 60k PPL | 100k PPL | Peak VRAM | Sleeps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen GPT-2 124M (128w) | 56.34 | 59.59 | 51.57 | 2,447 MB | 0 |
| Unified Mind (No Sleep) | 36.84 | 40.36 | **36.35** | 2,565 MB | 0 |
| Unified Mind (Full + Sleep) | 37.68 | 41.33 | 37.22 | **2,843 MB** | 104 |

### 2. 30,000-Token Cross-Novel Interference (~15x Cache Overflow, GPT-2 124M)
| Configuration (512-Slot Cap) | Immediate PPL | Post-30k PPL | Post Hit (S/D) | Sleeps |
| :--- | :---: | :---: | :---: | :---: |
| Frozen GPT-2 124M | 1370.40 | 1370.40 | 0.0% / 0.0% | 0 |
| Unified Mind (No Sleep) | 426.22 | 964.51 | 98.7% / 0.0% | 0 |
| **Unified Mind (Full + Sleep)** | **409.38** | **690.22** | 54.1% / **42.4%** | **34** |

### 3. 3-Seed Scale-Up on Qwen2.5-1.5B-Instruct (Seeds 42, 43, 44)
| System | Imm. PPL | Post-30k PPL | 10-Fact Post-5k QA | Memory / Encoder |
| :--- | :---: | :---: | :---: | :---: |
| Frozen Qwen2.5-1.5B (128w) | 111.38 | 111.38 | 0 / 10 | $\mathcal{O}(1)$ / None |
| Bounded kNN-LM (512 slots) | 103.39 | 148.51 | — | $\mathcal{O}(1)$ 512 slots |
| Unbounded kNN-LM Oracle | 82.12 | **85.96** | — | $\mathcal{O}(N)$ 35,072 slots |
| Standard RAG (`all-MiniLM`) | — | — | **9 / 10** | External +22M |
| Unified Mind (No Sleep) | 84.39 ± 2.55 | **112.18 ± 2.33** | — | $\mathcal{O}(1)$ 512 slots |
| **Unified Mind (Full + Sleep)** | **80.22 ± 8.65** | 115.42 ± 8.68 | **5.0 ± 0.0 / 10** *(6.7 ± 0.6 Pure Dense)* | $\mathcal{O}(1)$ Native |

## Quickstart (Reproducible on Free Colab T4)
```bash
pip install -r requirements.txt
python scripts/run_v24_3seed.py
```
