from app.config import Settings


def test_settings_loads_env_alias() -> None:
    settings = Settings.model_validate({"GEMINI_API_KEY": "x"})
    assert settings.gemini_api_key == "x"

