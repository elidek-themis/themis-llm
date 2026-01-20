from pathlib import Path

# Paths
ROOT_PATH = Path(__file__).parent.parent.parent
# Data
DATA_PATH = ROOT_PATH.joinpath("data")
CONFIG_PATH = DATA_PATH.joinpath("conf")
