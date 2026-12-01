"""Regenerate the Chinese GEOMETRY report from actual server artifacts, including incomplete runs."""
import argparse
import json
import shlex
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts.geometry.run_experiment import plan, used_tokens


def records(path):
    for line in path.read_text().splitlines() if path.exists() else ():
        try:
            yield json.loads(line)
        except ValueError:
            continue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('runs/docs/reports/GEOMETRY.md'))
    args = parser.parse_args()
    root = args.root.resolve()
    manifest_path = root / 'source_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    model_path = root / 'model_manifest.json'
    models = json.loads(model_path.read_text()) if model_path.exists() else {}
    outcomes, grouped = [], defaultdict(list)
    for job in plan():
        for path in sorted((root / 'jobs' / job['id']).glob('*/result.json')):
            outcome = json.loads(path.read_text())
            if outcome.get('stop_reason', '').startswith(('model_error', 'killed')):
                continue
            trajectory = list(records(path.parent / 'trajectory.jsonl'))
            feedback = [r.get('feedback', {}) for r in trajectory]
            # Count actual error reports, not mentions in model reasoning or successful program output.
            ik = sum('inverse-kinematics solution' in f.get('error', '') for f in feedback)
            end = next((r['time'] for r in reversed(trajectory) if r.get('event') == 'result'), None)
            wall = end - int(path.parent.name.rsplit('__', 1)[1]) if end is not None else outcome['elapsed_s']
            item = {**job, **outcome, 'run': str(path.parent), 'ik_errors_reported': ik, 'wall_s': round(wall, 1)}
            outcomes.append(item)
            grouped[job['benchmark'], job['family'], job['source']].append(item)
    now = datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(timespec='seconds')
    lines = ['# 场景几何实验', '', f'更新时间：{now}。', '',
             f'已写出结果的回合：{len(outcomes)}/44；累计已报告 token（含中断回合）：{used_tokens(root):,}。', '',
             '本报告只统计磁盘上的真实任务结果；未完成条件不当作失败或零分。'
             '基础设施中断单列，其已报告 token 仍计入总预算；断连请求未返回的用量无法获知。', '',
             '## 实现与复现', '',
             f'- 基础提交：`{manifest.get("commit", "尚未记录")}`；评测 agent/环境由 `source_manifest.json` 的 SHA256 固定，'
             '最终辅助脚本及源码归档见 `source_snapshot_manifest.json`、`evaluated_sources.tar.gz`。',
             f'- 运行目录：`{root}`。',
             f'- Depth Pro 提交：`{models.get("depth_pro", {}).get("commit", "尚未记录")}`；'
             '权重 SHA256、PyTorch/timm 版本、RoboDojo/DexJoCo 提交见 `model_manifest.json`。',
             '- RoboDojo：`direct_geometry_robodojo`、`cap_geometry_robodojo`。',
             '- DexJoCo：`cap_delegate_geometry_dexjoco`。保留 `robot.vla`，因为现有基线为 CaP Delegate，'
             'Allegro 手指需要已有策略；四个条件使用同一基线，避免同时改变控制算法。',
             '- 模型仅 `gpt-6-astra`；RoboDojo stack_blocks：seed 0，每格 3 回合；'
             'DexJoCo pick_bucket：seed 0–4，每格 5 回合。冒烟回合计入总数。',
             '- `none` 只用 RGB、标定和配置的桌面平面；`sim` 用原生光轴深度；'
             '`predicted` 通过 HTTP 发送当前 RGB PNG 和 K，接收米制深度。',
             '- Direct 的 `point/measure/ray/point_at_height/triangulate` 为工具；CaP 的相同方法位于 `robot`，'
             '另有 `robot.camera`。`point` 返回可见表面点；`measure` 返回可见点云的近似中心和尺寸。',
             '- `--depth-image-cameras` 默认空，关闭额外深度图；可指定相机启用固定 0–3 米伪彩色图。',
             '- 深度服务：[Apple 官方 ml-depth-pro](https://github.com/apple-aiml-research/ml-depth-pro)，'
             '独立 venv、FP16、仅绑定 127.0.0.1:6010；'
             '传入当前相机的已知像素焦距 Tensor，不使用物体真值。权重及推理留在服务端。'
             '当前启动：`GPU=0 bash scripts/geometry/serve_depth.sh`；'
             '用户已允许使用所有空闲 GPU，不再限于原规范的 6–9。',
             '- 几何工具不读取物体 ID、位姿或评分；仅离线 check_accuracy.py 为测量读取真值。',
             '- 正式矩阵的 agent/环境源码 SHA256 见 `source_manifest.json`；恢复调度和报告脚本的版本'
             '另外记录在 `orchestration_revisions.jsonl`。DexJoCo 预实验后补强过一次首次几何查询提示，'
             '旧结果单列为预实验，详见下文及 `source_revision.json`；RoboDojo 与基线代码未因此改变。'
             'RoboDojo 几何变体启用与渲染投影一致的相机标定；'
             '基线沿用原标定，因此基线与 none 的差别包含标定修正及工具/提示词。', '',
             '## 条件汇总', '',
             '| 基准 | 算法 | 深度 | 成功/完成/计划 | 平均得分 | token/回合 | 秒/回合 | 决策/回合 | 几何调用合计 | 已报告 IK 失败合计 |',
             '|---|---|---|---|---|---|---|---|---|---|']
    keys = list(dict.fromkeys((j['benchmark'], j['family'], j['source']) for j in plan()))
    for key in keys:
        items = grouped[key]
        expected = 3 if key[0] == 'robodojo' else 5
        if not items:
            lines.append(f'| {" | ".join(key)} | 未完成/0/{expected} | — | — | — | — | — | — |')
            continue
        means = [f'{statistics.mean(i.get(field, 0) for i in items):.1f}'
                 for field in ('score', 'total_tokens', 'wall_s', 'decisions')]
        calls = Counter()
        for item in items:
            calls.update(item.get('geometry_calls', {}))
        lines.append(f'| {" | ".join(key)} | {sum(bool(i.get("success")) for i in items)}/{len(items)}/{expected} | '
                     + ' | '.join(means) + f' | {sum(calls.values())} | {sum(i["ik_errors_reported"] for i in items)} |')
    lines += ['', '墙钟时间从回合目录创建计至写出结果，包含仿真初始化，不含之后的视频编码与进程收尾；'
              '时间戳精度约 1 秒。原始 result.json 的 elapsed_s 只计 reset 后时间，未用它冒充总墙钟。', '',
              'IK 口径：只数工具反馈实际报告的 “inverse-kinematics solution” 错误；'
              '程序自行捕获且不输出的异常不在此计数。DexJoCo 使用原生位姿控制器，没有相同 IK 错误接口。'
              '空抓需要视频人工标注，本表未以夹爪闭合次数冒充空抓次数。', '', '## 逐回合记录', '',
              '| ID | 成功 | 得分 | token | 秒 | 决策 | 几何调用明细 | IK | 停止原因 | 目录 |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for item in outcomes:
        lines.append(f'| {item["id"]} | {item.get("success")} | {item.get("score")} | '
                     f'{item.get("total_tokens")} | {item.get("wall_s")} | {item.get("decisions")} | '
                     f'{json.dumps(item.get("geometry_calls", {}))} | {item["ik_errors_reported"]} | '
                     f'{item.get("stop_reason")} | `{item["run"]}` |')
    lines += ['', '## 基础设施中断', '',
              '以下回合不进入成功率和平均得分。主表的 token/秒均值只针对有效回合；'
              '总预算另外包含这些中断的已报告用量。每次调度启动，每个条件最多追加两次模型/传输故障重试；'
              '真实任务失败不会重试。', '',
              '| 条件 | 已报告 token | 原因 | 目录 |', '|---|---|---|---|']
    for run in sorted((root / 'invalid_attempts').glob('*/*')):
        metadata = run / 'result.json' if (run / 'result.json').exists() else run / 'interruption.json'
        info = json.loads(metadata.read_text()) if metadata.exists() else {}
        tokens = max([info.get('total_tokens', 0) or 0,
                      *(r.get('total_tokens', 0) or 0 for r in records(run / 'trajectory.jsonl'))])
        lines.append(f'| {run.parent.name} | {tokens} | {info.get("stop_reason", "未完成，待审计")} | `{run}` |')
    retry = root / 'diagnostics/startup_retry.json'
    if retry.exists():
        lines += ['', '另有一个 Isaac 初始化卡住的启动尝试：在 reset 和首次模型调用之前冻结，'
                  '换 GPU 重启；该尝试消耗 0 个已报告 token，见 `diagnostics/startup_retry.json`。']
    if (root / 'model_proxy.json').exists():
        lines += ['', '模型服务多次在响应返回前断连，因此后续启动的回合经本机 HTTP 传输代理，'
                  '对同一请求最多尝试三次。初期 6011 代理原样转发 JSON；后期 6012 代理请求上游 SSE，'
                  '完整拼接文本、工具参数和 usage 后才向 agent 返回 JSON，并限制上游并发为 2。'
                  '服务器原出口对相同图片请求断连，SSH CONNECT 出口对照在 4.44 秒返回；'
                  '随后 6014 代理通过该 TLS 隧道转发，并发为 4。隧道只转发加密字节，'
                  '任务进程和推理请求的生成仍全部在 GPU 服务器。对照用量也计入总预算；'
                  '详见 diagnostics/*transport_probe.json。'
                  '只调整传输方式，模型、采样参数和 agent 源码未改动。'
                  '直连/代理路径见 commands.jsonl 的 model_transport；逐请求尝试及已报告用量见 '
                  'provider_requests.jsonl，其中 upstream_stream 标记 SSE 请求，network_route 记录网络路径。已报告 token 用量'
                  '按回合与 agent 记录取最大值，避免重复计数，'
                  '并包含已返回代理、未送达 agent 的响应。前期直连和后期代理的时延条件不同，'
                  '墙钟比较需结合这项限制。']
    commands = list(records(root / 'commands.jsonl'))
    capped = []
    for record in commands:
        command = record['command']
        cap = int(command[command.index('--max-total-tokens') + 1])
        if cap < 2_000_000:
            capped.append(f'{record["job"]["id"]}: {cap:,}')
    if capped:
        lines += ['', '为遵守全局 1500 万预算，部分回合因保守并发预留或扣除中断费用，'
                  '启动时 token 上限低于默认 200 万；因此各次尝试的上限并非完全一致。'
                  '这些上限不是按任务成败调整，实际命令和 token_budget 停止原因均保留：', '',
                  *[f'- {item}' for item in capped]]
    formal_tokens = sum(i.get('total_tokens', 0) or 0 for i in outcomes)
    other_tokens = {}
    for section in ('invalid_attempts', 'pilot_attempts'):
        subtotal = 0
        for run in (root / section).glob('*/*'):
            info = json.loads((run / 'result.json').read_text()) if (run / 'result.json').exists() else {}
            subtotal += max([info.get('total_tokens', 0) or 0,
                             *(r.get('total_tokens', 0) or 0 for r in records(run / 'trajectory.jsonl'))])
        other_tokens[section] = subtotal
    residual = used_tokens(root) - formal_tokens - sum(other_tokens.values())
    residual_sources = '代理补记、传输探测' + ('及尚在运行的回合' if len(outcomes) < 44 else '')
    lines += ['', f'用量拆分：正式有效回合已报告 {formal_tokens:,} token；'
              f'基础设施中断已报告 {other_tokens["invalid_attempts"]:,}；'
              f'预实验 {other_tokens["pilot_attempts"]:,}；'
              f'其余 {residual:,} 为{residual_sources}。'
              '所有部分均包含在顶部累计用量内；未返回 usage 的请求仍无法核算。']
    pilots = sorted((root / 'pilot_attempts').glob('*/*/result.json'))
    if pilots:
        lines += ['', '## DexJoCo 预实验与唯一一次提示修正', '',
                  '初版提示只建议使用几何 API。以下预实验直接调用 VLA，几何调用为 0，'
                  '因此没有进入正式矩阵。保留其真实成功/失败及全部用量，未将成功样本偷偷复用。'
                  '随后仅在 DexJoCo 几何变体中要求首次程序先调用 point/measure 并打印、检查结果，'
                  '再委托 VLA；三个深度来源统一使用该提示。基线不变。旧源码和清单保存在 '
                  '`pilot_sources/`、`pilot_source_manifest.json`，修正哈希见 `source_revision.json`。', '',
                  '| 条件 | 成功 | 得分 | token | 几何调用 | 目录 |', '|---|---|---|---|---|---|']
        for path in pilots:
            item = json.loads(path.read_text())
            lines.append(f'| {path.parent.parent.name} | {item["success"]} | {item["score"]} | '
                         f'{item.get("total_tokens", 0)} | {sum(item.get("geometry_calls", {}).values())} | `{path.parent}` |')
    lines += ['', '## 离线几何精度', '',
              '在初始场景投影目标物体中心，分别调用三种来源的 point。中心误差包含表面与内部原点的真实距离，'
              '以及遮挡。原规范的“相对物体中心 sim <1 cm”不等同于表面传感器精度，'
              '两项分别报告，不以表面误差替代中心验收项。'
              '表面参照为独立 PhysX/MuJoCo 射线；碰撞网格与渲染网格可能不同。'
              'RoboDojo 仅在离线诊断进程开启 headless 模式默认关闭的 PhysX scene queries，'
              '复现脚本为运行目录下的 `check_surface_robo.py`，未将此功能注入 agent。', '',
              '| 基准/seed | 目标 | 相机 | 来源 | 中心误差 cm | 表面误差 cm | 备注 |',
              '|---|---|---|---|---|---|---|']
    accuracy_paths = sorted((root / 'accuracy').glob('*/accuracy.json'))
    for path in accuracy_paths:
        measurement = json.loads(path.read_text())
        for row in measurement['records']:
            error = lambda key: f'{100 * row[key]:.3f}' if key in row else '—'
            lines.append(f'| {measurement["benchmark"]}/{measurement["seed"]} | {row["target"]} | '
                         f'{row["camera"]} | {row["source"]} | {error("object_origin_error_m")} | '
                         f'{error("surface_error_m")} | {row.get("error", row.get("reference_error", ""))} |')
    if not accuracy_paths:
        lines += ['', '尚无服务器离线测量结果。']
    else:
        simulation = [r for p in accuracy_paths for r in json.loads(p.read_text())['records']
                      if r['source'] == 'sim' and 'object_origin_error_m' in r]
        if simulation:
            center_max = max(r['object_origin_error_m'] for r in simulation)
            surface = [r['surface_error_m'] for r in simulation if 'surface_error_m' in r]
            lines += ['', f'中心误差验收：{"通过" if center_max < .01 else "未满足原规范的 <1 cm 门槛"}；'
                      f'当前最大中心误差 {center_max * 100:.3f} cm。']
            if surface:
                lines += [f'独立表面诊断：sim 最大表面误差 {max(surface) * 1000:.3f} mm；'
                          '这支持相机反投影及传感器深度一致，但不改变中心误差验收的结论。']
        for path in accuracy_paths:
            data = json.loads(path.read_text())
            if data['benchmark'] != 'robodojo':
                continue
            example = next((r for r in data['records'] if r['source'] == 'sim' and r['camera'] == 'head'
                            and 'reference_surface' in r), None)
            if example:
                z_surface, z_center = example['reference_surface'][2], example['true_object_origin'][2]
                lines += ['', f'具体例子：RoboDojo `{example["target"]}` 的内部原点 z={z_center:.6f} m，'
                          f'同一像素射线命中的可见表面 z={z_surface:.6f} m；'
                          f'仅高度差已达 {1000 * abs(z_surface - z_center):.2f} mm。']
                break
    lines += ['', '## 验证', '']
    validation = root / 'validation.json'
    if validation.exists():
        for name, evidence in json.loads(validation.read_text()).items():
            lines.append(f'- {name}：{evidence}')
    else:
        lines.append('尚未归档验证日志，不能据此宣称代码验收完成。')
    lines += ['', '## 实际命令', '',
              '从仓库根目录运行；先在私有 shell 中 `set -a; source ~/cleanrua/gpt.env; set +a`，'
              '再 `export CLEANRUA_MODEL_NAME=gpt-6-astra`。不要打印或复制 env 内容。', '',
              '服务命令（分别在持久终端中启动）：', '', '```sh',
              'GPU=0 bash scripts/geometry/serve_depth.sh',
              'GPU=0 PORT=6001 bash ~/cleanrua/serve_dexjoco.sh',
              'python -m scripts.geometry.model_proxy --audit runs/geometry/2026-11-27_v2/provider_requests.jsonl',
              'python -m scripts.geometry.model_proxy --port 6012 --stream-upstream --max-inflight 2 --audit runs/geometry/2026-11-27_v2/provider_requests.jsonl',
              '# 后期网络恢复：本机运行以下 relay（监听 16013），另开终端保持 SSH 隧道',
              'python runs/geometry/2026-11-27_v2/diagnostics/connect_relay.py',
              'ssh -N -R 127.0.0.1:6013:127.0.0.1:16013 -p 522 ps@sz.elu-ai.com.cn',
              '# 服务器端的后期代理',
              'python -m scripts.geometry.model_proxy --port 6014 --stream-upstream --max-inflight 4 --transport-proxy http://127.0.0.1:6013 --audit runs/geometry/2026-11-27_v2/provider_requests.jsonl',
              '```', '', '离线测量复现命令（先选择空闲 GPU；不调用 LLM）：', '', '```sh',
              'CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/RoboDojo/bin/python runs/geometry/2026-11-27_v2/check_surface_robo.py --benchmark robodojo --native-root /export/code/RoboDojo --output-dir runs/geometry/2026-11-27_v2/accuracy/robodojo_s0',
              'CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl ~/miniconda3/envs/dexjoco/bin/python -m scripts.geometry.check_accuracy --benchmark dexjoco --native-root /export/code/dexjoco --output-dir runs/geometry/2026-11-27_v2/accuracy/dexjoco_s0',
              '```', '', '完整计划及参数见 `plan.json`，已执行命令如下：', '']
    for record in records(root / 'commands.jsonl'):
        lines += [f'### {record["job"]["id"]}', '', '```sh', shlex.join(record['command']), '```', '']
    lines += ['## 结论与未完成事项', '']
    if len(outcomes) == 44:
        lines += ['全部 44 回合已有结果。每格仅 3 或 5 个样本，不能据此推断统计显著性；'
                  '效果比较应以以上实际成功数和得分为准。']
        stops = Counter(i['stop_reason'] for i in outcomes)
        lines += ['', f'有效回合停止原因：`{dict(stops)}`。其中因 token_budget 停止的回合为 '
                  f'{stops["token_budget"]}；并发预留造成的各次尝试上限差异仍完整保留。']
        for benchmark, family in dict.fromkeys((j['benchmark'], j['family']) for j in plan()):
            baseline = grouped[benchmark, family, 'baseline']
            baseline_success = sum(bool(i.get('success')) for i in baseline)
            lines += ['', f'{benchmark}/{family} 基线成功 {baseline_success}/{len(baseline)}，'
                      f'平均得分 {statistics.mean(i["score"] for i in baseline):.1f}。', '']
            for source in ('none', 'sim', 'predicted'):
                items = grouped[benchmark, family, source]
                successes = sum(bool(i.get('success')) for i in items)
                lines.append(f'- {source}：成功 {successes}/{len(items)}，'
                             f'平均得分 {statistics.mean(i["score"] for i in items):.1f}，'
                             f'较本组基线成功次数变化 {successes - baseline_success:+d}；'
                             f'平均已报告 token {statistics.mean(i.get("total_tokens", 0) for i in items):,.0f}。')
        families = list(dict.fromkeys((j['benchmark'], j['family']) for j in plan()))
        if all(sum(bool(i['success']) for i in grouped[*key, 'predicted']) <=
               sum(bool(i['success']) for i in grouped[*key, 'none']) for key in families):
            lines += ['', '本批数据没有显示 predicted 比 none 更高的成功数。']
        if all(i['success'] for i in grouped['robodojo', 'cap', 'baseline']):
            lines += ['', 'RoboDojo CaP 的基线已全部成功，存在天花板效应。']
        lines += ['', 'DexJoCo 每格仅五个种子，成功次数的少量差异不足以认定深度本身有害。'
                  'Direct 基线与 none 的比较还同时包含相机标定修正和几何工具/提示，'
                  '不能把差异全部归因于深度。结合上面的离线深度误差，'
                  '有预测深度的 agent 仍可使用桌面求交和三角化，因此成功不等于深度预测准确。']
    else:
        lines += [f'实验尚未完成（{len(outcomes)}/44），暂不作效果结论。GPU 资源、服务状态及冒烟检查通过后继续剩余计划。']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(lines) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
