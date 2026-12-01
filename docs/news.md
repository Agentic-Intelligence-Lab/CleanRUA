# Release notes

Newest first. CleanRUA follows [CleanRL](https://github.com/vwxyzjn/cleanrl): one algorithm per file, plus the
environment and the bookkeeping of a real run.

## 2026/12/01

Start supporting real-world tasks, beginning with Direct on a Franka workstation:
[`direct_franka.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct_franka.py) and its
[environment](environments/franka.md). The other paradigms will follow.

## 2026/11/25

Rerun both benchmarks with Qwen4-Max: Monitor did best on RoboDojo (4 of 8 tasks) and DexJoCo (33 of 50 episodes)
([evaluation](get-started/evaluation.md)).

## 2026/11/23

Add a prototype of about 100 lines for each paradigm, and move unproven variants to `cleanrua/experimental/`.

## 2026/11/21

Add `cap_explore`, which compiles its exploration into one program: 10 of 10 on DexJoCo `click_mouse` with no
model calls at test time. Code is renamed CaP.

## 2026/11/20

Add [DexJoCo](https://github.com/brave-eai/dexjoco) with dexterous hands. Delegate succeeded in 36 of 50 episodes,
Pi0.5 alone in 28 ([evaluation](get-started/evaluation.md)).

## 2026/11/19

Add `cap_delegate`, whose programs can call Pi0.5, and history compaction with Jev.

## 2026/11/18

Add CaP and Monitor, and rename Hybrid to Delegate.

## 2026/11/17

Add Hybrid: an MLLM hands local phases to Pi0.5.

## 2026/11/16

Add Direct: an MLLM moves the robot with motion tools.
