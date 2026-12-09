"""Populate `runs/ruaboard_demo` from real RoboDojo runs using `RUAWriter.add_xxx()`."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "ruaboard"))

from ruaboard import import_cleanrua_run  # noqa: E402

DEMO_EPISODES = [
    (
        "01_stack_bowls__cap_robodojo__gpt-6-astra-cdx",
        REPO_ROOT / "logs/20261202/20261202-paradigm-test/stack_bowls__cap_robodojo__0__1796295786",
    ),
    (
        "02_stack_bowls__direct_robodojo__gpt-6-astra-cdx",
        REPO_ROOT / "logs/20261202/20261202-paradigm-test/stack_bowls__direct_robodojo__0__1796276564",
    ),
    (
        "03_stack_bowls__direct_solve__reasoning_video",
        REPO_ROOT / "runs/solve_eval/stack_bowls__direct_solve_robodojo__0__1796382987",
    ),
    (
        "04_stack_bowls__cap_depth__video",
        REPO_ROOT / "runs/depth_robodojo/stack_bowls__cap_depth_robodojo__0__1796380577",
    ),
    (
        "05_stack_blocks__cap_depth__rgbd",
        REPO_ROOT / "runs/depth_isolated_v1/episodes/e002/runs/stack_blocks__cap_depth_robodojo__0__1796486908",
    ),
    (
        "06_stack_blocks__direct_depth__rgbd",
        REPO_ROOT / "runs/depth_isolated_v1/episodes/e006/runs/stack_blocks__direct_depth_robodojo__0__1796498925",
    ),
    (
        "07_stack_blocks__direct_rgb__video",
        REPO_ROOT / "runs/depth_ablation_5/episodes/e001/runs/stack_blocks__direct_robodojo__0__1796381339",
    ),
    (
        "08_click_mouse__cap_dexjoco__qwen4-max",
        REPO_ROOT / "logs/20261202/dexjoco-direct-cap-and-paradigm-review/runs/qwen4max/click_mouse__cap_dexjoco__0__1796124541",
    ),
]


def main() -> None:
    dst_root = REPO_ROOT / "runs" / "ruaboard_demo"
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for name, src in DEMO_EPISODES:
        if not (src / "trajectory.jsonl").is_file():
            print(f"[skip] Missing trajectory: {src}")
            continue
        info = import_cleanrua_run(
            src,
            dst_root / name,
            display_name=name,
            copy_media=False,
            tb_image_stride=4,
        )
        summaries.append(info)
        print(
            f"[ok] {name}: task={info['task']} alg={info['algorithm']} "
            f"success={info['success']} decisions={info['decisions']}"
        )

    print(f"\nPopulated {len(summaries)} demo runs into {dst_root}")


if __name__ == "__main__":
    main()
