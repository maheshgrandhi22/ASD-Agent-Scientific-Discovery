from unittest.mock import Mock, patch
import pytest
from src.agent.gemini_client import GeminiClient
from src.agent.execution_usage import usage_record, usage_session, load_session, summarize, tracked_stage


def response_data():
    return {"steps": [{"type": "model_output", "content": [{"type": "text", "text": "test answer"}]}],
            "usage": {"total_input_tokens": 1000, "total_output_tokens": 100, "total_thought_tokens": 20,
                      "total_cached_tokens": 0, "total_tool_use_tokens": 0, "total_tokens": 1120}}


def test_standard_estimate_includes_thoughts():
    r = usage_record("gemini-3.5-flash-lite", response_data())
    assert r["estimated_usd"] == pytest.approx(0.0006)
    assert r["total_tokens"] == 1120


def test_missing_unknown_model_and_tool_usage_not_free():
    assert usage_record("gemini-3.5-flash-lite", {})["estimated_usd"] is None
    assert usage_record("unknown", response_data())["estimated_usd"] is None
    d = response_data(); d["usage"]["total_tool_use_tokens"] = 5
    assert usage_record("gemini-3.5-flash-lite", d)["estimated_usd"] is None


def test_text_call_role_and_session_isolation(tmp_path):
    client = GeminiClient(api_key="fake-key")
    response = Mock(); response.json.return_value = response_data()
    @tracked_stage("Hypothesis Generator")
    def invoke():
        return client.generate_text("private prompt")
    with patch("src.agent.gemini_client.requests.post", return_value=response):
        with usage_session(tmp_path) as a:
            assert invoke() == "test answer"
        with usage_session(tmp_path) as b:
            pass
    events = load_session(a, tmp_path)
    s = summarize(events)
    assert s["api_calls"] == 1 and s["costed_calls"] == 1
    assert s["roles"][0]["role"] == "Hypothesis Generator"
    assert s["stage_timings"][0]["duration_seconds"] >= 0
    assert summarize(load_session(b, tmp_path))["api_calls"] == 0
    log = (tmp_path / (a + ".jsonl")).read_text()
    assert all(secret not in log for secret in ("fake-key", "private prompt", "test answer"))


def test_image_and_failed_request(tmp_path):
    image = tmp_path / "test.png"; image.write_bytes(b"test image bytes")
    client = GeminiClient(api_key="fake")
    response = Mock(); response.json.return_value = response_data()
    with usage_session(tmp_path) as sid:
        with patch("src.agent.gemini_client.requests.post", return_value=response):
            assert client.analyze_image(image, "describe") == "test answer"
        with patch("src.agent.gemini_client.requests.post", side_effect=TimeoutError("secret error")):
            with pytest.raises(TimeoutError):
                client.generate_text("test")
    s = summarize(load_session(sid, tmp_path))
    assert s["api_calls"] == 2 and s["failed_api_calls"] == 1 and s["unpriced_calls"] == 1
    assert s["reported_tokens"]["total_input_tokens"] == 1000
    assert s["calls_with_reported_tokens"]["total_input_tokens"] == 1
    assert "secret error" not in (tmp_path / (sid + ".jsonl")).read_text()


def test_unusable_response_still_counts_reported_tokens(tmp_path):
    d = response_data(); d["steps"] = []
    response = Mock(); response.json.return_value = d
    with usage_session(tmp_path) as sid:
        with patch("src.agent.gemini_client.requests.post", return_value=response):
            with pytest.raises(ValueError):
                GeminiClient(api_key="fake").generate_text("test")
    s = summarize(load_session(sid, tmp_path))
    assert s["failed_api_calls"] == 1 and s["costed_calls"] == 1
