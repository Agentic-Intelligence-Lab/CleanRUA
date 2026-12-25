"""Direct on an ARX X5 workstation. See docs/installation/arx.md."""
from dataclasses import dataclass
from pathlib import Path

import tyro

from cleanrua import direct_franka
from cleanrua_utils.arx_env import ARXEnv


@dataclass
class Args(direct_franka.Args):
    exp_name: str = 'direct_arx'
    config: Path = Path('station.json')
    """station configuration: drivers, cameras and limits (docs/installation/arx.md)"""


class RUAgent(direct_franka.RUAgent):
    system_prompt = direct_franka.RUAgent.system_prompt.replace('Franka', 'ARX X5')


def run(args: Args):
    direct_franka.run(args, env_cls=ARXEnv, agent_cls=RUAgent)


if __name__ == '__main__':
    run(tyro.cli(Args))
