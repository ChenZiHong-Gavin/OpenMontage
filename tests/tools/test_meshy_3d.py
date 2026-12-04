"""Contracts for the Meshy 3D asset tool. Every Meshy call is mocked; nothing is billed."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import jsonschema
import pytest
import requests

from tools.base_tool import ToolStatus
from tools.graphics import meshy_3d
from tools.graphics.meshy_3d import Meshy3D
from tools.tool_registry import ToolRegistry


GLB = b"glTF" + b"\x02\x00\x00\x00" + b"mesh-bytes"
PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"


class _Response:
    def __init__(self, payload=None, status_code=200, content=b"", headers=None):
        self._payload = payload
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        for start in range(0, len(self.content), chunk_size):
            yield self.content[start:start + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _succeeded(glb_url):
    """A finished v2 task: the files are under ``output``."""
    return {"id": "t", "status": "SUCCEEDED", "progress": 100, "output": {"model_urls": {"glb": glb_url}}}


TASKS = "https://api.meshy.ai/openapi/v2/tasks/"


class _Meshy:
    """A scripted stand-in for api.meshy.ai that records every request."""

    def __init__(self, monkeypatch, *, tasks=None, post=None, mesh=GLB):
        self.posts: list[tuple[str, dict]] = []
        self.gets: list[str] = []
        self.sleeps: list[float] = []
        self._tasks = tasks or {}
        self._post = post or (
            lambda url, payload, count: _Response({"id": f"task-{count}", "status": "PENDING", "output": None}, 202)
        )
        self._mesh = mesh
        monkeypatch.setenv("MESHY_API_KEY", "msy_test")
        monkeypatch.setattr(meshy_3d.time, "sleep", self.sleeps.append)
        monkeypatch.setattr(meshy_3d.requests, "post", self._on_post)
        monkeypatch.setattr(meshy_3d.requests, "get", self._on_get)

    def _on_post(self, url, headers=None, json=None, timeout=None):
        assert headers["Authorization"] == "Bearer msy_test"
        self.posts.append((url, json))
        return self._post(url, json, len(self.posts))

    def _on_get(self, url, headers=None, timeout=None, stream=False):
        self.gets.append(url)
        if url.startswith("https://assets.example/"):
            assert headers is None, "the API key must not be sent to the asset host"
            return _Response(content=self._mesh)
        assert url.startswith(TASKS), f"v2 reads every task on the Tasks route, not {url}"
        task_id = url.rsplit("/", 1)[-1]
        script = self._tasks.get(task_id)
        if script is None:
            return _Response(_succeeded(f"https://assets.example/{task_id}.glb?sig=1"))
        item = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def no_network(monkeypatch):
    """Fail the test if the tool reaches Meshy at all."""
    monkeypatch.setenv("MESHY_API_KEY", "msy_test")

    def _unexpected(*_args, **_kwargs):
        raise AssertionError("Meshy must not be called for rejected inputs")

    monkeypatch.setattr(meshy_3d.requests, "post", _unexpected)
    monkeypatch.setattr(meshy_3d.requests, "get", _unexpected)


def test_registry_discovers_meshy_under_3d_asset_generation():
    registry = ToolRegistry()
    registry.discover("tools")
    assert "meshy_3d" in {tool.name for tool in registry.get_by_capability("3d_asset_generation")}


def test_tool_contract_metadata(monkeypatch):
    monkeypatch.delenv("MESHY_API_KEY", raising=False)
    tool = Meshy3D()
    assert tool.get_status() == ToolStatus.UNAVAILABLE
    assert tool.dependencies == ["env:MESHY_API_KEY"]
    assert tool.retry_policy.max_retries == 0, "a billed task must not be resubmitted automatically"
    info = tool.get_info()
    assert info["provider"] == "meshy"
    assert info["capability"] == "3d_asset_generation"
    monkeypatch.setenv("MESHY_API_KEY", "msy_test")
    assert tool.get_status() == ToolStatus.AVAILABLE


def test_published_schema_matches_tool_inputs():
    schema = json.loads(Path("schemas/tools/meshy_3d.schema.json").read_text(encoding="utf-8"))
    assert set(schema["properties"]) == set(Meshy3D.input_schema["properties"])
    assert schema["required"] == Meshy3D.input_schema["required"]
    jsonschema.validate({"operation": "text_to_3d", "prompt": "a brass lantern", "output_path": "a.glb"}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"operation": "rig", "output_path": "a.glb"}, schema)


def test_missing_key_fails_before_any_request(monkeypatch, tmp_path):
    monkeypatch.delenv("MESHY_API_KEY", raising=False)
    result = Meshy3D().execute({"operation": "text_to_3d", "prompt": "a cottage", "output_path": str(tmp_path / "a.glb")})
    assert not result.success
    assert "MESHY_API_KEY" in (result.error or "")


def test_cost_matrix():
    tool = Meshy3D()
    assert tool.estimate_credits({"operation": "text_to_3d"}) == 30
    assert tool.estimate_credits({"operation": "text_to_3d", "texture": False}) == 20
    assert tool.estimate_credits({"operation": "image_to_3d", "ai_model": "meshy-6"}) == 30
    assert tool.estimate_credits({"operation": "image_to_3d", "ai_model": "meshy-6-lite"}) == 15
    assert tool.estimate_credits({"operation": "multi_image_to_3d", "ai_model": "meshy-6-lite", "texture": False}) == 5
    assert tool.estimate_cost({"operation": "text_to_3d"}) == 0.6
    assert tool.estimate_cost({"operation": "image_to_3d", "ai_model": "meshy-6-lite", "texture": False}) == 0.1


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        ({"operation": "rig"}, "Unknown operation"),
        ({"operation": "text_to_3d"}, "prompt is required"),
        ({"operation": "text_to_3d", "prompt": "x" * 801}, "at most 800"),
        ({"operation": "text_to_3d", "prompt": "a lantern", "image_url": "https://example.com/a.png"}, "takes no image input"),
        ({"operation": "text_to_3d", "prompt": "a lantern", "image_paths": ["a.png", "b.png"]}, "takes no image input"),
        ({"operation": "text_to_3d", "prompt": "a lantern", "ai_model": "meshy-5"}, "Unknown ai_model"),
        ({"operation": "image_to_3d"}, "exactly one of image_url or image_path"),
        ({"operation": "image_to_3d", "image_url": "https://example.com/a.png", "image_path": "a.png"}, "exactly one"),
        ({"operation": "image_to_3d", "image_url": "https://example.com/a.png", "prompt": "a lantern"}, "takes no prompt"),
        ({"operation": "image_to_3d", "image_urls": ["https://example.com/a.png", "https://example.com/b.png"]}, "takes one image"),
        ({"operation": "multi_image_to_3d", "image_url": "https://example.com/a.png"}, "remove image_url"),
        ({"operation": "multi_image_to_3d", "image_urls": ["https://example.com/a.png"]}, "two to four"),
        ({"operation": "multi_image_to_3d", "image_urls": ["https://example.com/a.png"] * 5}, "two to four"),
        ({"operation": "text_to_3d", "prompt": "a lantern", "texture": False, "enable_pbr": True}, "enable_pbr needs texture"),
        ({"operation": "text_to_3d", "prompt": "a lantern", "texture": False, "texture_prompt": "rust"}, "texture_prompt needs texture"),
        ({"operation": "text_to_3d", "prompt": "a lantern", "target_polycount": 50}, "between 100 and 300000"),
        ({"operation": "text_to_3d", "prompt": "a lantern", "should_remesh": False, "topology": "quad"}, "should_remesh is true"),
        ({"operation": "text_to_3d", "prompt": "a lantern", "texture_model": "meshy-5"}, "Unknown texture_model"),
        ({"operation": "text_to_3d", "prompt": "a lantern", "texture": False, "texture_model": "meshy-7"}, "texture_model needs texture"),
        ({"operation": "image_to_3d", "image_url": "https://example.com/a.png", "texture_model": "meshy-n1", "enable_pbr": True}, "cannot make PBR maps"),
        ({"operation": "image_to_3d", "image_url": "https://example.com/a.png", "texture_model": "meshy-n1", "texture_prompt": "rust"}, "takes no texture_prompt"),
        ({"operation": "image_to_3d", "image_url": "https://example.com/a.png", "texture_model": "meshy-n1", "topology": "quad"}, "quad topology"),
        ({"operation": "text_to_3d", "prompt": "a lantern", "ai_model": "meshy-6-lite", "texture_model": "meshy-n1"}, "needs a reference image"),
    ],
)
def test_invalid_inputs_are_rejected_without_calling_meshy(no_network, tmp_path, inputs, expected):
    result = Meshy3D().execute({"output_path": str(tmp_path / "asset.glb"), **inputs})
    assert not result.success
    assert expected in (result.error or "")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        ({"image_url": "file:///etc/passwd"}, "http(s) URLs"),
        ({"image_path": "missing.png"}, "image not found"),
        ({"image_path": "notes.txt"}, "accepts .jpg"),
    ],
)
def test_unusable_images_are_rejected_without_calling_meshy(no_network, tmp_path, image, expected):
    if "image_path" in image:
        image = {"image_path": str(tmp_path / image["image_path"])}
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    result = Meshy3D().execute({"operation": "image_to_3d", "output_path": str(tmp_path / "out" / "a.glb"), **image})
    assert not result.success
    assert expected in (result.error or "")
    assert result.data["task_ids"] == {}
    assert not (tmp_path / "out").exists()


def test_oversized_local_image_is_rejected_without_calling_meshy(no_network, monkeypatch, tmp_path):
    source = tmp_path / "huge.png"
    source.write_bytes(PNG)
    monkeypatch.setattr(meshy_3d, "_MAX_IMAGE_BYTES", 4)
    result = Meshy3D().execute({"operation": "image_to_3d", "image_path": str(source), "output_path": str(tmp_path / "a.glb")})
    assert not result.success
    assert "up to 20 MB" in (result.error or "")


def test_text_to_3d_is_one_textured_task(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch, tasks={"task-1": [
        _Response({"status": "PENDING"}),
        _Response({"status": "IN_PROGRESS", "progress": 40}),
        _Response(_succeeded("https://assets.example/lantern.glb")),
    ]})
    output = tmp_path / "lantern.glb"
    result = Meshy3D().execute({
        "operation": "text_to_3d", "prompt": "a brass lantern", "output_path": str(output),
        "ai_model": "meshy-6-lite", "texture_model": "meshy-6-lite", "texture_prompt": "aged brass",
        "topology": "quad", "target_polycount": 8000,
    })
    assert result.success, result.error
    assert [url for url, _ in meshy.posts] == ["https://api.meshy.ai/openapi/v2/text-to-3d"]
    assert meshy.posts[0][1] == {
        "prompt": "a brass lantern", "ai_model": "meshy-6-lite", "target_formats": ["glb"],
        "should_remesh": True, "topology": "quad", "target_polycount": 8000,
        "should_texture": True, "texture_model": "meshy-6-lite", "enable_pbr": True, "texture_prompt": "aged brass",
    }
    assert "mode" not in meshy.posts[0][1], "preview/refine is retired on March 15, 2027"
    assert meshy.gets[:3] == [TASKS + "task-1"] * 3
    assert meshy.gets[-1] == "https://assets.example/lantern.glb"
    assert output.read_bytes() == GLB
    assert result.data["task_ids"] == {"generate": "task-1"}
    assert result.data["credits"] == 15
    assert result.cost_usd == 0.3
    provenance = json.loads(output.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    assert provenance["provider"] == "meshy"
    assert provenance["task_ids"] == {"generate": "task-1"}
    assert provenance["credits"] == 15
    assert provenance["parameters"]["texture_model"] == "meshy-6-lite"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["lantern.glb", "lantern.provenance.json"]


def test_text_to_3d_defaults_to_meshy_7_textures(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch)
    result = Meshy3D().execute({"operation": "text_to_3d", "prompt": "a brass lantern", "output_path": str(tmp_path / "a.glb")})
    assert result.success, result.error
    payload = meshy.posts[0][1]
    assert payload["ai_model"] == "latest"
    assert payload["texture_model"] == "meshy-7"
    assert payload["enable_pbr"] is True
    assert result.data["credits"] == 30


def test_untextured_text_to_3d_sends_no_texture_options(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch)
    result = Meshy3D().execute({
        "operation": "text_to_3d", "prompt": "a stone bridge", "texture": False, "output_path": str(tmp_path / "bridge"),
    })
    assert result.success, result.error
    assert meshy.posts[0][1] == {
        "ai_model": "latest", "target_formats": ["glb"], "should_texture": False, "prompt": "a stone bridge",
    }
    assert result.data["credits"] == 20
    assert Path(result.data["output"]).name == "bridge.glb"


def test_meshy_n1_textures_without_pbr_by_default(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch)
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "texture_model": "meshy-n1",
        "output_path": str(tmp_path / "a.glb"),
    })
    assert result.success, result.error
    assert meshy.posts[0][1]["texture_model"] == "meshy-n1"
    assert meshy.posts[0][1]["enable_pbr"] is False


def test_image_to_3d_sends_a_local_image_as_a_data_uri(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch)
    source = tmp_path / "concept.png"
    source.write_bytes(PNG)
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_path": str(source), "enable_pbr": False,
        "output_path": str(tmp_path / "hero.glb"),
    })
    assert result.success, result.error
    url, payload = meshy.posts[0]
    assert url == "https://api.meshy.ai/openapi/v2/image-to-3d"
    assert payload == {
        "ai_model": "latest", "target_formats": ["glb"], "should_texture": True, "texture_model": "meshy-7",
        "enable_pbr": False, "image_url": "data:image/png;base64," + base64.b64encode(PNG).decode("ascii"),
    }
    assert result.data["task_ids"] == {"generate": "task-1"}
    assert result.data["credits"] == 30


def test_untextured_image_to_3d_sends_no_texture_options(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch)
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/concept.webp", "texture": False,
        "output_path": str(tmp_path / "hero.glb"),
    })
    assert result.success, result.error
    assert meshy.posts[0][1] == {
        "ai_model": "latest", "target_formats": ["glb"], "should_texture": False,
        "image_url": "https://example.com/concept.webp",
    }


def test_multi_image_to_3d_keeps_image_order(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch)
    front, side = tmp_path / "front.png", tmp_path / "side.jpg"
    front.write_bytes(PNG)
    side.write_bytes(b"jpeg-bytes")
    result = Meshy3D().execute({
        "operation": "multi_image_to_3d", "image_paths": [str(front), str(side)],
        "output_path": str(tmp_path / "statue.glb"),
    })
    assert result.success, result.error
    url, payload = meshy.posts[0]
    assert url == "https://api.meshy.ai/openapi/v2/multi-image-to-3d"
    assert "image_url" not in payload
    assert payload["texture_model"] == "meshy-7"
    assert [item.split(";")[0] for item in payload["image_urls"]] == ["data:image/png", "data:image/jpeg"]
    assert meshy.gets[0] == TASKS + "task-1"


def test_polling_retries_rate_limits_server_and_network_errors(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch, tasks={"task-1": [
        _Response({"type": "rate_limited", "code": "rate_limit_exceeded", "message": "slow down"}, 429, headers={"Retry-After": "7"}),
        _Response(None, status_code=502),
        requests.ConnectionError("connection reset"),
        _Response(_succeeded("https://assets.example/ok.glb")),
    ]})
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(tmp_path / "a.glb"),
    })
    assert result.success, result.error
    assert len(meshy.posts) == 1, "a transient poll failure must not create a second billed task"
    assert 7.0 in meshy.sleeps, "Retry-After sets the wait before the next read"


def test_first_read_waits_the_retry_after_from_the_create_response(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch, post=lambda *_args: _Response({"id": "task-1", "status": "PENDING"}, 202, headers={"Retry-After": "12"}))
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(tmp_path / "a.glb"),
    })
    assert result.success, result.error
    assert meshy.sleeps[0] == 12.0


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, {"type": "invalid_input", "code": "request_invalid", "message": "Invalid ID"}),
        (404, {"type": "not_found", "code": "task_not_found", "message": "Task not found"}),
        (403, {"type": "permission_denied", "code": "access_denied", "message": "nope"}),
    ],
)
def test_polling_stops_at_once_on_other_errors(monkeypatch, tmp_path, status, body):
    meshy = _Meshy(monkeypatch, tasks={"task-1": [_Response(body, status)]})
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(tmp_path / "a.glb"),
        "poll_timeout_seconds": 900,
    })
    assert not result.success
    assert len(meshy.gets) == 1, "a non-transient read error must not be retried until the deadline"
    error = result.error or ""
    assert f"Meshy task task-1 could not be read (HTTP {status} {body['code']}: {body['message']}" in error
    assert "generate task-1" in error


def test_rejected_request_reports_meshy_code_and_spends_nothing(monkeypatch, tmp_path):
    _Meshy(monkeypatch, post=lambda *_args: _Response(
        {"type": "insufficient_credits", "code": "insufficient_credits", "message": "Insufficient credits"}, 402,
    ))
    result = Meshy3D().execute({
        "operation": "text_to_3d", "prompt": "a brass lantern", "output_path": str(tmp_path / "a.glb"),
    })
    assert not result.success
    assert "HTTP 402 insufficient_credits: Insufficient credits" in (result.error or "")
    assert "does not have enough credits" in (result.error or "")
    assert "already created" not in (result.error or "")
    assert result.cost_usd == 0
    assert "msy_test" not in (result.error or "")


@pytest.mark.parametrize(
    ("status", "body", "headers", "expected", "absent"),
    [
        (429, {"code": "pending_task_limit_reached", "message": "Too many pending tasks"}, {},
         "wait for one to finish", "rate limit"),
        (429, {"code": "rate_limit_exceeded", "message": "Too many requests"}, {"Retry-After": "3"},
         "rate limit reached; wait 3 seconds", "wait for one to finish"),
        (403, {"code": "moderation_blocked_nsfw", "message": "Blocked"}, {},
         "content moderation blocked", "allowlist"),
        (403, {"code": "ip_not_authorized", "message": "1.2.3.4 is not allowed"}, {},
         "outside the API key's IP allowlist", "moderation"),
        (403, {"code": "plan_upgrade_required", "message": "Upgrade"}, {},
         "plan does not allow", "moderation"),
        (401, {"code": "api_key_invalid", "message": "Invalid API key"}, {},
         "check MESHY_API_KEY", "moderation"),
    ],
)
def test_request_errors_branch_on_the_v2_code(monkeypatch, tmp_path, status, body, headers, expected, absent):
    _Meshy(monkeypatch, post=lambda *_args: _Response(body, status, headers=headers))
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(tmp_path / "a.glb"),
    })
    error = result.error or ""
    assert not result.success
    assert body["message"] in error
    assert expected in error
    assert absent not in error


def test_failed_task_stays_traceable_and_says_when_a_retry_can_help(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch, tasks={"task-1": [
        _Response({"status": "FAILED", "task_error": {"type": "server_error", "code": None, "message": "texture worker crashed"}}),
    ]})
    result = Meshy3D().execute({
        "operation": "text_to_3d", "prompt": "a brass lantern", "output_path": str(tmp_path / "a.glb"),
    })
    assert not result.success
    assert len(meshy.posts) == 1
    error = result.error or ""
    assert "task-1 failed (server_error): texture worker crashed" in error
    assert "a new task may succeed" in error
    assert "generate task-1" in error
    assert "about 30 credits" in error
    assert result.data["task_ids"] == {"generate": "task-1"}
    assert list(tmp_path.iterdir()) == []


def test_failed_task_with_bad_input_does_not_suggest_a_retry(monkeypatch, tmp_path):
    _Meshy(monkeypatch, tasks={"task-1": [
        _Response({"status": "FAILED", "task_error": {"type": "invalid_input", "code": None, "message": "no object found"}}),
    ]})
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(tmp_path / "a.glb"),
    })
    assert "no object found" in (result.error or "")
    assert "a new task may succeed" not in (result.error or "")


def test_poll_timeout_names_the_running_task(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch, tasks={"task-1": [_Response({"status": "IN_PROGRESS"})]})
    clock = iter(range(0, 10_000, 20))
    monkeypatch.setattr(meshy_3d.time, "monotonic", lambda: next(clock))
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png",
        "output_path": str(tmp_path / "a.glb"), "poll_timeout_seconds": 60,
    })
    assert not result.success
    assert "task-1 did not finish before the poll timeout" in (result.error or "")
    assert len(meshy.posts) == 1


@pytest.mark.parametrize(
    "model_urls",
    [None, {}, {"glb": ""}, {"glb": "http://assets.example/plain.glb"}, {"glb": "file:///tmp/a.glb"}],
)
def test_success_without_a_usable_glb_url_is_an_error(monkeypatch, tmp_path, model_urls):
    _Meshy(monkeypatch, tasks={"task-1": [_Response({"status": "SUCCEEDED", "output": {"model_urls": model_urls}})]})
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(tmp_path / "a.glb"),
    })
    assert not result.success
    assert "without a GLB download URL" in (result.error or "")
    assert "generate task-1" in (result.error or "")


def test_non_glb_download_is_discarded(monkeypatch, tmp_path):
    _Meshy(monkeypatch, mesh=b"<html>expired link</html>")
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(tmp_path / "a.glb"),
    })
    assert not result.success
    assert "not a binary glTF" in (result.error or "")
    assert list(tmp_path.iterdir()) == []


def test_oversized_download_is_discarded(monkeypatch, tmp_path):
    _Meshy(monkeypatch)
    monkeypatch.setattr(meshy_3d, "_MAX_MESH_BYTES", 8)
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(tmp_path / "a.glb"),
    })
    assert not result.success
    assert "larger than" in (result.error or "")
    assert list(tmp_path.iterdir()) == []


def test_output_name_never_comes_from_the_provider(monkeypatch, tmp_path):
    _Meshy(monkeypatch, tasks={"task-1": [_Response(
        _succeeded("https://assets.example/../../escape.obj?name=../../evil.glb"),
    )]})
    target = tmp_path / "assets" / "hero.fbx"
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(target),
    })
    assert result.success, result.error
    assert sorted(path.name for path in target.parent.iterdir()) == ["hero.glb", "hero.provenance.json"]
    assert [path.name for path in tmp_path.iterdir()] == ["assets"]
