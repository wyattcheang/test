import os
from dotenv import load_dotenv

load_dotenv()

# Example: enforce required keys
required_keys = [
    "WS_URL",
    "GRAPHQL_URL",
    "SLACK_WEBHOOK_URL",
    "VIDEO_PATH",
    "EXTRACTION_PATH",
    "GRID_SAVE_PATH",
    "PRIORITY_LIST_PATH",
    "PRODUCTION_MODEL_PATH",
]

missing = [k for k in required_keys if k not in os.environ]
if missing:
    raise EnvironmentError(
        f"Missing required environment variables: {', '.join(missing)}"
    )

from .api import *
from .types import *
from .utils import *
from .trackers import *
from .managers import *
from .structures import *
from .base_stream import BaseStream
from .base_france_racing import BaseFranceRacing
