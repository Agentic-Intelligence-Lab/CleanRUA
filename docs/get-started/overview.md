# Overview

It takes two steps to run CleanRUA:

- **Install an environment.** Each one is a plain Gymnasium environment, simulated or real. Pick one and follow its guide.

    | Environment | Type | Robot | Installation |
    |---|---|---|---|
    | RoboDojo | Simulation | Two ARX X5 arms | [Guide](../installation/robodojo.md) |
    | DexJoCo | Simulation | Panda arms with Allegro hands | [Guide](../installation/dexjoco.md) |
    | RoboTwin | Simulation | Dual arms (native embodiment) | [Guide](../installation/robotwin.md) |
    | Franka | Real world | Franka arms, your own drivers | [Guide](../environments/franka.md) |

- **Run an agent.** Each agent file pairs one algorithm with one environment. Configure your MLLM and start the agent.

    ```sh
    export CLEANRUA_MODEL_NAME=YOUR_MODEL
    export CLEANRUA_BASE_URL=YOUR_PROVIDER
    export CLEANRUA_API_KEY=YOUR_API_KEY
    # Solve the RoboDojo tasks with the `direct` mode.
    python -m cleanrua.direct_robodojo --native-root /path/to/RoboDojo --task stack_bowls
    ```

To compare agents over several seeds, see the [evaluation](evaluation.md) page.

To use the current conversation for model replies without an external API, see
[RoboTwin session testing](../installation/robotwin.md#run-using-the-current-conversation).
RoboTwin Direct/CaP require no VLA; Delegate/Monitor can load the official Pi_05 checkpoint in a local child
process. Start with the [four-agent guide](../installation/robotwin.md), then consult the
[environment contract](../environments/robotwin.md) and [validation report](../experiments/robotwin.md).
