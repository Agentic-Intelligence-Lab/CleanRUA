"""End-to-end tests for RUABoard Writer API, TensorBoard plugin ordering, and HTTP routes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from werkzeug.test import Client

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "ruaboard") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "ruaboard"))

from ruaboard import RUAWriter, import_cleanrua_run  # noqa: E402
from tensorboard import default as tb_default  # noqa: E402
from tensorboard import program as tb_program  # noqa: E402


def _make_tb_client(logdir: Path) -> Client:
    tb = tb_program.TensorBoard(plugins=tb_default.get_plugins())
    tb.configure(argv=["ruaboard", "--logdir", str(logdir), "--load_fast=false"])
    data_provider, deprecated_mux = tb._make_data_provider()
    if deprecated_mux is not None:
        deprecated_mux.Reload()
    from tensorboard.backend import application

    app = application.TensorBoardWSGIApp(
        tb.flags,
        tb.plugin_loaders,
        data_provider,
        tb.assets_zip_provider,
        deprecated_mux,
    )
    return Client(app)


def test_rua_writer_and_default_main_page(tmp_path: Path) -> None:
    run_dir = tmp_path / "demo_run"
    rgb_ego = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb_ego[:, :, 1] = 180
    rgb_left = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb_left[:, :, 0] = 200
    rgb_right = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb_right[:, :, 2] = 220
    metric_depth = np.linspace(0.4, 1.2, 120 * 160, dtype=np.float32).reshape(120, 160)

    with RUAWriter(
        run_dir,
        model="Qwen4-Max",
        algorithm="direct_depth_robodojo",
        task="stack_bowls",
        instruction="Stack the three bowls together.",
        step_limit=800,
    ) as writer:
        writer.add_rua_step(
            1,
            rgb={
                "left_wrist": rgb_left,
                "egocentric": rgb_ego,
                "right_wrist": rgb_right,
            },
            depth={"egocentric": metric_depth},
            reasoning="Localize left and right bowls from egocentric RGB-D view.",
            action_name="move",
            action_args={
                "targets": [
                    {"arm": "left", "pose": [-0.3, -0.07, 0.85, 0, 1.5, 1.57], "gripper": 1}
                ],
                "profile": "approach",
            },
            usage={"total_tokens": 2400, "prompt_tokens": 2100, "completion_tokens": 300, "reasoning_tokens": 120},
            ok=True,
            stop_reason="targets_reached",
            steps=14,
            native_steps=14,
            arms={"left": {"pose": [-0.3, -0.07, 0.85, 0, 1.5, 1.57], "gripper": 1.0, "pos_error_m": 0.0012}},
            think_time_s=4.2,
            exec_time_s=1.8,
        )
        writer.add_episode_result(
            success=True,
            score=100.0,
            decisions=1,
            native_steps=14,
            model_s=4.2,
            env_s=1.8,
            elapsed_s=6.0,
            total_tokens=2400,
            total_reward=1.0,
        )

    client = _make_tb_client(tmp_path)

    # 1. Verify RUABoard is the FIRST enabled plugin (fixed default main page!)
    r_list = client.get("/data/plugins_listing")
    assert r_list.status_code == 200
    plugins = json.loads(r_list.get_data(as_text=True))
    plugin_keys = list(plugins.keys())
    assert plugin_keys[0] == "ruaboard", f"Expected ruaboard first, got {plugin_keys[:4]}"
    assert plugins["ruaboard"]["enabled"] is True
    assert plugins["ruaboard"]["tab_name"] == "Studio"
    # Native TensorBoard plugins are ALSO enabled and populated!
    assert plugins["scalars"]["enabled"] is True
    assert plugins["custom_scalars"]["enabled"] is True
    assert plugins["images"]["enabled"] is True
    assert plugins["text"]["enabled"] is True
    assert plugins["hparams"]["enabled"] is True

    # 2. Verify /runs and /episode endpoints
    r_runs = client.get("/data/plugin/ruaboard/runs")
    assert r_runs.status_code == 200
    runs_payload = json.loads(r_runs.get_data(as_text=True))
    assert len(runs_payload["runs"]) == 1
    run_info = runs_payload["runs"][0]
    assert run_info["model"] == "Qwen4-Max"
    assert run_info["success"] is True
    assert run_info["has_depth_images"] is True

    r_ep = client.get(f"/data/plugin/ruaboard/episode?run={run_info['run_id']}")
    assert r_ep.status_code == 200
    ep = json.loads(r_ep.get_data(as_text=True))
    assert len(ep["steps"]) == 1
    step1 = ep["steps"][0]
    assert step1["timing"]["think_time_s"] == 4.2
    assert step1["timing"]["exec_time_s"] == 1.8
    assert "egocentric" in step1["cameras"]["rgb"]
    assert "egocentric" in step1["cameras"]["depth"]

    # 3. Verify media asset serving and security headers
    img_url = step1["cameras"]["depth"]["egocentric"]["url"]
    media_qs = img_url.split("?", 1)[1]
    r_media = client.get(f"/data/plugin/ruaboard/media?{media_qs}")
    assert r_media.status_code == 200
    assert r_media.headers.get("X-Content-Type-Options") == "nosniff"
    assert r_media.headers.get("Content-Type") == "image/png"


def test_import_real_robodojo_run_and_byte_range_video(tmp_path: Path) -> None:
    src = REPO_ROOT / "runs/solve_eval/stack_bowls__direct_solve_robodojo__0__1796382987"
    if not (src / "trajectory.jsonl").is_file():
        return
    dst = tmp_path / "robodojo_stack_bowls"
    import_cleanrua_run(src, dst)

    client = _make_tb_client(tmp_path)
    r_ep = client.get("/data/plugin/ruaboard/episode?run=robodojo_stack_bowls")
    assert r_ep.status_code == 200
    ep = json.loads(r_ep.get_data(as_text=True))
    assert ep["result"]["success"] is True
    assert len(ep["videos"]) == 1
    assert len(ep["steps"]) == 4
    assert "Triangulated rims" in (ep["steps"][1]["llm"]["reasoning"] or "")

    # Verify HTTP Range 206 Partial Content for smooth video scrubbing
    vid_qs = ep["videos"][0]["url"].split("?", 1)[1]
    r_vid = client.get(
        f"/data/plugin/ruaboard/media?{vid_qs}",
        headers={"Range": "bytes=0-1023"},
    )
    assert r_vid.status_code == 206
    assert len(r_vid.get_data()) == 1024
