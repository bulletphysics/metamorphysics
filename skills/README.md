# Bullet 4 & Metamorphysics Agent Skills

Portable Agent Skill kit designed for **Agy / Gemini 4**, **Codex / Astra 6.3**, and **Claude CLI / Opus 5.5**.

## Install the `mmp-fast-rl` Skill

From the `metamorphysics` repository root, symlink `skills/mmp-fast-rl` into your coding agent's skills directory:

```bash
# Antigravity (Agy)
ln -s "$PWD/skills/mmp-fast-rl" ~/.gemini/antigravity/skills/mmp-fast-rl

# Claude CLI
ln -s "$PWD/skills/mmp-fast-rl" ~/.claude/skills/mmp-fast-rl

# Codex CLI
ln -s "$PWD/skills/mmp-fast-rl" ~/.codex/skills/mmp-fast-rl
```

## Contents
- `mmp-fast-rl/SKILL.md` — 7-stage single-CUDA-graph porting & 3-axis curriculum playbook.
- `mmp-fast-rl/references/` — 8 progressive-disclosure reference guides distilled from Go2 WalkStand, MicroDuck, Unitree G1, Wuji Hand 2, MMP_Dex, ViSiR-Parkour, and MimicKit. `08_stock_first_then_specialize.md` is the shortest path.
- `mmp-fast-rl/scripts/` — Reusable parity-probe and CUDA-graph benchmark scaffolds.
- `prompts/researcher_prompts.md` — Ready-to-paste starter prompts for researchers.
- `../docs/llms.txt` — Machine-readable index for web-enabled agents.
