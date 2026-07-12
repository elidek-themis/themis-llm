# ruff: noqa: E402
from dotenv import load_dotenv

load_dotenv()

from importlib.metadata import version

from themis.meta import table_print

__version__ = version("themis-llm")

__all__ = [
    "__version__",
    "table_print",
]
