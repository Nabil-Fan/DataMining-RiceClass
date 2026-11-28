import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.synthetic import make_rice_frame  # noqa: E402


@pytest.fixture(scope="session")
def rice_df():
    return make_rice_frame(600)
