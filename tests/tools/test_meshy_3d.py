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
    def __init__(self, payload=None, status_code=200, content=b""):
        self._payload = payload
        self.status_code = status_code
        self.content = content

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


class _Meshy:
    """A scripted stand-in for api.meshy.ai that records every request."""

    def __init__(self, monkeypatch, *, tasks=None, post=None, mesh=GLB):
        self.posts: list[tuple[str, dict]] = []
        self.gets: list[str] = []
        self._tasks = tasks or {}
        self._post = post or (lambda url, payload, count: _Response({"result": f"task-{count}"}))
        self._mesh = mesh
        monkeypatch.setenv("MESHY_API_KEY", "msy_test")
        monkeypatch.setattr(meshy_3d.time, "sleep", lambda _seconds: None)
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
        task_id = url.rsplit("/", 1)[-1]
        script = self._tasks.get(task_id)
        if script is None:
            return _Response({"status": "SUCCEEDED", "model_urls": {"glb": f"https://assets.example/{task_id}.glb?sig=1"}})
        return script.pop(0) if len(script) > 1 else script[0]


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


def test_text_to_3d_runs_preview_then_refine(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch, tasks={"task-1": [
        _Response({"status": "PENDING"}),
        _Response({"status": "IN_PROGRESS", "progress": 40}),
        _Response({"status": "SUCCEEDED", "model_urls": {"glb": "https://assets.example/preview.glb"}}),
    ]})
    output = tmp_path / "lantern.glb"
    result = Meshy3D().execute({
        "operation": "text_to_3d", "prompt": "a brass lantern", "output_path": str(output),
        "ai_model": "meshy-6-lite", "texture_prompt": "aged brass", "topology": "quad", "target_polycount": 8000,
    })
    assert result.success, result.error
    assert [url for url, _ in meshy.posts] == ["https://api.meshy.ai/openapi/v2/text-to-3d"] * 2
    preview, refine = (payload for _, payload in meshy.posts)
    assert preview == {
        "mode": "preview", "prompt": "a brass lantern", "ai_model": "meshy-6-lite", "target_formats": ["glb"],
        "should_remesh": True, "topology": "quad", "target_polycount": 8000,
    }
    assert refine == {
        "mode": "refine", "preview_task_id": "task-1", "enable_pbr": True,
        "target_formats": ["glb"], "texture_prompt": "aged brass",
    }
    assert meshy.gets[-1] == "https://assets.example/task-2.glb?sig=1"
    assert output.read_bytes() == GLB
    assert result.data["task_ids"] == {"preview": "task-1", "refine": "task-2"}
    assert result.data["credits"] == 15
    assert result.cost_usd == 0.3
    provenance = json.loads(output.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    assert provenance["provider"] == "meshy"
    assert provenance["task_ids"] == {"preview": "task-1", "refine": "task-2"}
    assert provenance["credits"] == 15
    assert sorted(path.name for path in tmp_path.iterdir()) == ["lantern.glb", "lantern.provenance.json"]


def test_untextured_text_to_3d_never_creates_a_refine_task(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch)
    result = Meshy3D().execute({
        "operation": "text_to_3d", "prompt": "a stone bridge", "texture": False, "output_path": str(tmp_path / "bridge"),
    })
    assert result.success, result.error
    assert len(meshy.posts) == 1
    assert meshy.posts[0][1]["mode"] == "preview"
    assert result.data["credits"] == 20
    assert Path(result.data["output"]).name == "bridge.glb"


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
    assert url == "https://api.meshy.ai/openapi/v1/image-to-3d"
    assert payload == {
        "ai_model": "latest", "target_formats": ["glb"], "should_texture": True, "enable_pbr": False,
        "image_url": "data:image/png;base64," + base64.b64encode(PNG).decode("ascii"),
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
    assert url == "https://api.meshy.ai/openapi/v1/multi-image-to-3d"
    assert "image_url" not in payload
    assert [item.split(";")[0] for item in payload["image_urls"]] == ["data:image/png", "data:image/jpeg"]
    assert meshy.gets[0] == "https://api.meshy.ai/openapi/v1/multi-image-to-3d/task-1"


def test_polling_retries_rate_limits_and_server_errors(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch, tasks={"task-1": [
        _Response({"message": "slow down"}, status_code=429),
        _Response(None, status_code=502),
        _Response(None),
        _Response({"status": "SUCCEEDED", "model_urls": {"glb": "https://assets.example/ok.glb"}}),
    ]})
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(tmp_path / "a.glb"),
    })
    assert result.success, result.error
    assert len(meshy.posts) == 1, "a transient poll failure must not create a second billed task"


def test_rejected_request_reports_meshy_message_and_spends_nothing(monkeypatch, tmp_path):
    _Meshy(monkeypatch, post=lambda *_args: _Response({"message": "Insufficient credits"}, status_code=402))
    result = Meshy3D().execute({
        "operation": "text_to_3d", "prompt": "a brass lantern", "output_path": str(tmp_path / "a.glb"),
    })
    assert not result.success
    assert "HTTP 402: Insufficient credits" in (result.error or "")
    assert "already created" not in (result.error or "")
    assert result.cost_usd == 0
    assert "msy_test" not in (result.error or "")


def test_refine_failure_keeps_the_paid_preview_traceable(monkeypatch, tmp_path):
    meshy = _Meshy(monkeypatch, tasks={"task-2": [
        _Response({"status": "FAILED", "task_error": {"message": "texture worker crashed"}}),
    ]})
    result = Meshy3D().execute({
        "operation": "text_to_3d", "prompt": "a brass lantern", "output_path": str(tmp_path / "a.glb"),
    })
    assert not result.success
    assert len(meshy.posts) == 2
    error = result.error or ""
    assert "task-2 failed: texture worker crashed" in error
    assert "preview task-1" in error and "refine task-2" in error
    assert "about 30 credits" in error
    assert result.data["task_ids"] == {"preview": "task-1", "refine": "task-2"}
    assert result.cost_usd == 0.6
    assert list(tmp_path.iterdir()) == []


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
    _Meshy(monkeypatch, tasks={"task-1": [_Response({"status": "SUCCEEDED", "model_urls": model_urls})]})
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
    _Meshy(monkeypatch, tasks={"task-1": [_Response({
        "status": "SUCCEEDED", "model_urls": {"glb": "https://assets.example/../../escape.obj?name=../../evil.glb"},
    })]})
    target = tmp_path / "assets" / "hero.fbx"
    result = Meshy3D().execute({
        "operation": "image_to_3d", "image_url": "https://example.com/a.png", "output_path": str(target),
    })
    assert result.success, result.error
    assert sorted(path.name for path in target.parent.iterdir()) == ["hero.glb", "hero.provenance.json"]
    assert [path.name for path in tmp_path.iterdir()] == ["assets"]
