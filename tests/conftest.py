import pytest
from deepeval.models import OllamaModel


@pytest.fixture(scope="session")
def ollama_judge_model():
    return OllamaModel(
        "phi3:medium",
        "http://localhost:11434"
    )