from pathlib import Path

from ppteval.agents.gpt5x_agent import GPT5xAgent
from ppteval.run_benchmark import create_agent_config
from ppteval.verify.ppt.verifier import _rubric_completion


def test_astra_preset_uses_public_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    preset = Path(__file__).resolve().parents[1] / "configs" / "gpt-6.2-astra.yaml"
    config = create_agent_config(preset)
    assert (config.agent_type, config.endpoint, config.model_name) == ("gpt5x", "openai", "gpt-6.2-astra")
    assert config.api_key == "test-key"
    assert GPT5xAgent(preset).client.api_key == config.api_key


def test_terra_preserves_short_rubric_answers_and_other_judges():
    options = {"messages": [{"role": "user", "content": "Yes or no?"}], "temperature": 0.1, "max_completion_tokens": 5}
    terra = _rubric_completion(dict, model="openai/gpt-6.1-terra", **options)
    assert terra == {
        "model": "openai/gpt-6.1-terra",
        "messages": options["messages"],
        "max_completion_tokens": 5,
        "extra_body": {"reasoning_effort": "none"},
    }
    other = _rubric_completion(dict, model="openai/gpt-4o", **options)
    assert other == {"model": "openai/gpt-4o", **options}
