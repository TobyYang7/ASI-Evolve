import os

from Evolve.utils.config import load_config


def test_load_config_resolves_env_vars(tmp_path, monkeypatch):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "\n".join(
            [
                "api:",
                "  api_key: ${TEST_API_KEY}",
                "nested:",
                "  values:",
                "    - ${TEST_API_KEY}",
                "    - plain",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("TEST_API_KEY", "secret-value")

    config = load_config(config_path=str(config_file))

    assert config["api"]["api_key"] == "secret-value"
    assert config["nested"]["values"] == ["secret-value", "plain"]


def test_load_config_defaults_wandb_to_disabled():
    config = load_config()

    assert config["logging"]["wandb"]["enabled"] is False
