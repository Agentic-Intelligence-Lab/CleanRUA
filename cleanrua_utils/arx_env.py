"""Single- or dual-arm ARX X5 workstation. See docs/installation/arx.md."""
from pathlib import Path

from cleanrua_utils.franka_env import FrankaEnv, check_station


class ARXEnv(FrankaEnv):
    """Use the same station drivers and TCP commands as Franka, with six measured joints per arm."""

    joint_count = 6


if __name__ == '__main__':
    check_station(ARXEnv, Path('runs/arx_check'))
