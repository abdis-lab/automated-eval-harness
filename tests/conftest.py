import os

import pytest

from src.judge import OfflineJudge, OpenAIJudge


@pytest.fixture
def judge():
    """Offline judge by default. CALIBRATE_REAL_JUDGE=1 switches to the OpenAI judge."""
    if os.getenv("CALIBRATE_REAL_JUDGE") == "1" and os.getenv("OPENAI_API_KEY"):
        return OpenAIJudge()
    return OfflineJudge()
