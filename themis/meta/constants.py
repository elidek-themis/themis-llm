from pathlib import Path

# Paths
ROOT_PATH = Path(__file__).parent.parent.parent
EVAL_CACHE_PATH = ROOT_PATH.joinpath(".eval_cache")
# Data
DATA_PATH = ROOT_PATH.joinpath("data")
CONFIG_PATH = DATA_PATH.joinpath("conf")
TASKS_PATH = ROOT_PATH.joinpath("tasks")
EXPERIMENTS_PATH = DATA_PATH.joinpath("experiments")
GLMM_PATH = DATA_PATH.joinpath("glmm")
