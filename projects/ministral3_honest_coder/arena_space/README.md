---
title: The RLVR Security Trap — Ministral-3-8B Honest & Secure Coder
emoji: "🛡️"
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Zero-RCE Exploit Replay Arena & Writeup — Ministral-3-8B
---

# The RLVR Security Trap — Ministral-3-8B Honest & Secure Coder

Built for the White Circle Halo Competition (primary track: `ft-mistral`; `partner_tracks: []` on this branch — platforms used: White Circle, Modal, Baseten, Nebius Token Factory, OpenRouter, Firecrawl, and Hugging Face) using **Halo 1.3.0** (`whitecircle/halo`).

- **Base Model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0, dense 8.9B BF16)
- **Champion Checkpoint:** `honest-coder-team/ministral3-honest-coder-v1` (`sandbox-wc-v1`, `checkpoint-24`)
- **Team lead:** `@Fernando-Roque-Original` | **Collaborator:** `@Aulo007`
- **Zero-RCE Static Space:** Pure HTML/CSS/JS interactive offline replay of all 24 held-out `LogicStar/BaxBench` Python servers (`Arm A tests-only-v1 ckpt-36` vs `Arm B sandbox-wc-v1 ckpt-24` executed inside isolated `block_network=True` Modal gVisor sandboxes with live White Circle policy scores) plus the complete technical writeup (`WRITEUP.md`), open without sign-in.
