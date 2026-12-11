
from capstone.llm import MockChatClient, parse_json_object, stable_seed


def test_parse_json_object_plain():
    assert parse_json_object('{"a": 1}') == {"a": 1}


def test_parse_json_object_embedded_and_fenced():
    assert parse_json_object('Sure! {"a": 1} done') == {"a": 1}
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_object_failure():
    assert parse_json_object("") is None
    assert parse_json_object('{"a": ') is None
    assert parse_json_object("no json here") is None


def test_mock_client_is_offline_and_deterministic():
    c = MockChatClient()
    c.pending = '{"x": 1}'
    r1 = c.chat([{"role": "user", "content": "hi"}])
    r2 = c.chat([{"role": "user", "content": "hi"}])
    assert r1.text == r2.text == '{"x": 1}'
    assert r1.model == "mock-teacher"
    assert len(c.calls) == 2


def test_stable_seed_is_stable():
    assert stable_seed("a", 1) == stable_seed("a", 1)
    assert stable_seed("a", 1) != stable_seed("a", 2)


def test_chat_client_requires_model_for_real_backend(tmp_path):
    from capstone.llm.client import ChatClient, GatewayError

    c = ChatClient(base_url="http://127.0.0.1:9", api_key="x", model="", max_retries=0)
    try:
        c.chat([{"role": "user", "content": "hi"}])
        raised = False
    except GatewayError:
        raised = True
    assert raised
