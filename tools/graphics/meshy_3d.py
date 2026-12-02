"""Text/image/multi-image-to-3D through the Meshy API.

Meshy bills in prepaid credits. Text-to-3D is two separately billed tasks
(a ``preview`` mesh, then a ``refine`` that textures it); image-to-3D and
multi-image-to-3D are one task each. Every task id this tool creates is written
to the result and to the error text, so a paid result can always be traced.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)


_API_BASE = "https://api.meshy.ai"
_TEXT_PATH = "/openapi/v2/text-to-3d"
_IMAGE_PATH = "/openapi/v1/image-to-3d"
_MULTI_IMAGE_PATH = "/openapi/v1/multi-image-to-3d"
_OPERATIONS = ("text_to_3d", "image_to_3d", "multi_image_to_3d")
_MODELS = ("latest", "meshy-7.1", "meshy-6", "meshy-6-lite")
_PROMPT_MAX_CHARS = 800
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_MESH_BYTES = 1024 * 1024 * 1024
_IMAGE_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
_GLB_MAGIC = b"glTF"

# Credits per task, from https://docs.meshy.ai/en/api/pricing (checked 2026-12-02).
# Texturing at the default 2K resolution adds 10 credits to the mesh-only price.
_MESH_CREDITS = {"latest": 20, "meshy-7.1": 20, "meshy-6": 20, "meshy-6-lite": 5}
_TEXTURE_CREDITS = 10
# Meshy sells credits, not dollars, and the price per credit depends on the plan.
# US$0.02 is the Pro monthly rate (US$20 for 1,000 credits); larger plans pay less.
_USD_PER_CREDIT = 0.02

_TRANSIENT_STATUS = {429, 500, 502, 503, 504}
_POLL_INTERVAL_SECONDS = 5


class _MeshyError(RuntimeError):
    """A failure whose message is safe and useful to show to the user."""


def _api_key() -> str | None:
    return os.environ.get("MESHY_API_KEY") or None


def _credits(operation: str, ai_model: str, texture: bool) -> int:
    mesh = _MESH_CREDITS.get(ai_model, _MESH_CREDITS["latest"])
    return mesh + (_TEXTURE_CREDITS if texture else 0)


def _image_reference(url: Any, path: Any) -> str:
    """Return what Meshy accepts as an image: an http(s) URL or a base64 data URI."""
    if url:
        text = str(url)
        if text.startswith("data:image/"):
            return text
        if urlparse(text).scheme not in {"http", "https"}:
            raise _MeshyError("image URLs must be http(s) URLs or data:image/ URIs")
        return text
    source = Path(str(path)).expanduser()
    mime = _IMAGE_MIME.get(source.suffix.lower())
    if mime is None:
        raise _MeshyError(f"{source.name}: Meshy accepts .jpg, .jpeg, .png and .webp images")
    if not source.is_file():
        raise _MeshyError(f"image not found: {source}")
    size = source.stat().st_size
    if size > _MAX_IMAGE_BYTES:
        raise _MeshyError(f"{source.name} is {size} bytes; Meshy accepts images up to 20 MB")
    return f"data:{mime};base64,{base64.b64encode(source.read_bytes()).decode('ascii')}"


def _error_detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    message = body.get("message") if isinstance(body, dict) else None
    return f"HTTP {response.status_code}" + (f": {message}" if message else "")


def _create_task(path: str, payload: dict[str, Any], headers: dict[str, str]) -> str:
    response = requests.post(f"{_API_BASE}{path}", headers=headers, json=payload, timeout=60)
    if response.status_code >= 400:
        raise _MeshyError(f"Meshy rejected the request ({_error_detail(response)})")
    try:
        task_id = response.json().get("result")
    except (ValueError, AttributeError):
        task_id = None
    if not isinstance(task_id, str) or not task_id:
        raise _MeshyError("Meshy accepted the request but returned no task id")
    return task_id


def _wait_for_task(path: str, task_id: str, headers: dict[str, str], deadline: float) -> dict[str, Any]:
    """Poll one task until it succeeds. Rate limits and server errors are retried."""
    while time.monotonic() < deadline:
        try:
            response = requests.get(f"{_API_BASE}{path}/{task_id}", headers=headers, timeout=30)
        except requests.RequestException:
            time.sleep(_POLL_INTERVAL_SECONDS)
            continue
        if response.status_code in _TRANSIENT_STATUS:
            time.sleep(_POLL_INTERVAL_SECONDS)
            continue
        if response.status_code >= 400:
            raise _MeshyError(f"Meshy task {task_id} could not be read ({_error_detail(response)})")
        try:
            task = response.json()
        except ValueError:
            task = None
        if not isinstance(task, dict):
            time.sleep(_POLL_INTERVAL_SECONDS)
            continue
        status = str(task.get("status", "")).upper()
        if status == "SUCCEEDED":
            return task
        if status in {"FAILED", "CANCELED"}:
            error = task.get("task_error")
            reason = error.get("message") if isinstance(error, dict) else None
            raise _MeshyError(f"Meshy task {task_id} {status.lower()}" + (f": {reason}" if reason else ""))
        time.sleep(_POLL_INTERVAL_SECONDS)
    raise _MeshyError(
        f"Meshy task {task_id} did not finish before the poll timeout. It may still complete; "
        "check it in the Meshy dashboard before creating another task"
    )


def _glb_url(task: dict[str, Any], task_id: str) -> str:
    urls = task.get("model_urls")
    url = urls.get("glb") if isinstance(urls, dict) else None
    if not isinstance(url, str) or urlparse(url).scheme != "https":
        raise _MeshyError(f"Meshy task {task_id} succeeded without a GLB download URL")
    return url


def _download_glb(url: str, target: Path) -> None:
    """Stream the mesh to ``target``; nothing in the path comes from the provider."""
    partial = target.with_name(target.name + ".part")
    written = 0
    try:
        with requests.get(url, timeout=180, stream=True) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    written += len(chunk)
                    if written > _MAX_MESH_BYTES:
                        raise _MeshyError("the downloaded mesh is larger than 1 GB; refusing to store it")
                    handle.write(chunk)
        with partial.open("rb") as handle:
            if handle.read(4) != _GLB_MAGIC:
                raise _MeshyError("the downloaded file is not a binary glTF (GLB) file")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


class Meshy3D(BaseTool):
    name = "meshy_3d"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "3d_asset_generation"
    provider = "meshy"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.ASYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API
    dependencies = ["env:MESHY_API_KEY"]
    install_instructions = (
        "Set MESHY_API_KEY. Create a key at https://www.meshy.ai/settings/api "
        "(API access needs a paid Meshy plan with API credits)."
    )
    agent_skills = ["3d-asset-generation", "threejs-loaders", "threejs-materials"]
    capabilities = ["text_to_3d", "image_to_3d", "multi_image_to_3d", "textured_glb", "pbr_mesh"]
    supports = {
        "text_to_3d": True,
        "image_to_3d": True,
        "multi_image_to_3d": True,
        "texture": True,
        "pbr": True,
        "target_polycount": True,
        "quad_topology": True,
        "glb": True,
        "seed": False,
    }
    best_for = [
        "Unique hero props and characters described in text",
        "Objects that must match one concept image or two to four views of the same object",
        "Low-cost drafts with meshy-6-lite before a final meshy-7.1 generation",
    ]
    not_good_for = [
        "Whole coherent worlds in one request",
        "Reproducible reruns that need a seed",
        "Repeated foliage or rocks that should come from a licensed local catalog",
    ]
    input_schema = {
        "type": "object",
        "required": ["operation", "output_path"],
        "properties": {
            "operation": {"type": "string", "enum": list(_OPERATIONS)},
            "prompt": {"type": "string", "minLength": 3, "maxLength": _PROMPT_MAX_CHARS},
            "image_url": {"type": "string"},
            "image_path": {"type": "string"},
            "image_urls": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
            "image_paths": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
            "output_path": {"type": "string"},
            "ai_model": {"type": "string", "enum": list(_MODELS), "default": "latest"},
            "texture": {"type": "boolean", "default": True},
            "enable_pbr": {"type": "boolean", "default": True},
            "texture_prompt": {"type": "string", "maxLength": _PROMPT_MAX_CHARS},
            "should_remesh": {"type": "boolean"},
            "topology": {"type": "string", "enum": ["triangle", "quad"]},
            "target_polycount": {"type": "integer", "minimum": 100, "maximum": 300000},
            "poll_timeout_seconds": {"type": "integer", "minimum": 30, "maximum": 1800, "default": 900},
        },
    }
    output_schema = {"type": "object"}
    artifact_schema = {"artifact": "3d_asset"}
    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=512, disk_mb=1000, network_required=True)
    # Creating a task is billed, so a failed run is never retried automatically.
    retry_policy = RetryPolicy(max_retries=0, retryable_errors=[])
    idempotency_key_fields = [
        "operation", "prompt", "image_url", "image_path", "image_urls", "image_paths",
        "ai_model", "texture", "enable_pbr", "texture_prompt", "should_remesh", "topology",
        "target_polycount",
    ]
    side_effects = [
        "calls the Meshy API and spends prepaid Meshy credits",
        "sends local input images to Meshy as base64 data",
        "writes a generated GLB and a provenance manifest",
    ]
    user_visible_verification = [
        "Inspect silhouette, back-side completion, topology, texture seams, and material response before scene assembly"
    ]
    quality_score = 0.88

    def get_status(self) -> ToolStatus:
        return ToolStatus.AVAILABLE if _api_key() else ToolStatus.UNAVAILABLE

    def estimate_credits(self, inputs: dict[str, Any]) -> int:
        return _credits(
            str(inputs.get("operation") or ""),
            str(inputs.get("ai_model") or "latest"),
            bool(inputs.get("texture", True)),
        )

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return round(self.estimate_credits(inputs) * _USD_PER_CREDIT, 3)

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        lite = inputs.get("ai_model") == "meshy-6-lite"
        return 120.0 if lite else 300.0

    @staticmethod
    def _validate(inputs: dict[str, Any]) -> str | None:
        """Return the first reason these inputs must not reach Meshy, if any."""
        operation = str(inputs.get("operation") or "")
        if operation not in _OPERATIONS:
            return f"Unknown operation {operation!r}; use one of {', '.join(_OPERATIONS)}"
        if not inputs.get("output_path"):
            return "output_path is required"
        ai_model = inputs.get("ai_model", "latest")
        if ai_model not in _MODELS:
            return f"Unknown ai_model {ai_model!r}; use one of {', '.join(_MODELS)}"

        single = [name for name in ("image_url", "image_path") if inputs.get(name)]
        multiple = [name for name in ("image_urls", "image_paths") if inputs.get(name)]
        prompt = inputs.get("prompt")
        if operation == "text_to_3d":
            if not isinstance(prompt, str) or len(prompt.strip()) < 3:
                return "prompt is required for text_to_3d"
            if len(prompt) > _PROMPT_MAX_CHARS:
                return f"prompt is {len(prompt)} characters; Meshy accepts at most {_PROMPT_MAX_CHARS}"
            if single or multiple:
                return f"text_to_3d takes no image input; remove {', '.join(single + multiple)}"
        else:
            if prompt:
                return f"{operation} takes no prompt; use texture_prompt to guide the texture"
            if operation == "image_to_3d":
                if multiple:
                    return f"image_to_3d takes one image; remove {', '.join(multiple)} or use multi_image_to_3d"
                if len(single) != 1:
                    return "image_to_3d needs exactly one of image_url or image_path"
            else:
                if single:
                    return f"multi_image_to_3d takes image_urls or image_paths; remove {', '.join(single)}"
                if len(multiple) != 1:
                    return "multi_image_to_3d needs exactly one of image_urls or image_paths"
                images = inputs[multiple[0]]
                if not isinstance(images, (list, tuple)) or not 2 <= len(images) <= 4:
                    return "multi_image_to_3d needs two to four images of the same object"

        texture = bool(inputs.get("texture", True))
        texture_prompt = inputs.get("texture_prompt")
        if texture_prompt:
            if not texture:
                return "texture_prompt needs texture: true"
            if len(str(texture_prompt)) > _PROMPT_MAX_CHARS:
                return f"texture_prompt is longer than {_PROMPT_MAX_CHARS} characters"
        if inputs.get("enable_pbr") is True and not texture:
            return "enable_pbr needs texture: true"
        polycount = inputs.get("target_polycount")
        if polycount is not None and not 100 <= int(polycount) <= 300000:
            return "target_polycount must be between 100 and 300000"
        if inputs.get("topology") not in (None, "triangle", "quad"):
            return "topology must be triangle or quad"
        if (polycount is not None or inputs.get("topology")) and inputs.get("should_remesh") is False:
            return "topology and target_polycount only apply when should_remesh is true"
        return None

    @staticmethod
    def _mesh_options(inputs: dict[str, Any]) -> dict[str, Any]:
        options: dict[str, Any] = {"ai_model": inputs.get("ai_model", "latest"), "target_formats": ["glb"]}
        should_remesh = inputs.get("should_remesh")
        if should_remesh is None and (inputs.get("topology") or inputs.get("target_polycount") is not None):
            should_remesh = True
        if should_remesh is not None:
            options["should_remesh"] = bool(should_remesh)
        for name in ("topology", "target_polycount"):
            if inputs.get(name) is not None:
                options[name] = inputs[name]
        return options

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        key = _api_key()
        if not key:
            return ToolResult(success=False, error="Meshy API key not set. " + self.install_instructions)
        problem = self._validate(inputs)
        if problem:
            return ToolResult(success=False, error=problem)

        operation = str(inputs["operation"])
        texture = bool(inputs.get("texture", True))
        enable_pbr = texture and bool(inputs.get("enable_pbr", True))
        output = Path(str(inputs["output_path"])).expanduser().resolve()
        if output.suffix.lower() != ".glb":
            output = output.with_suffix(".glb")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        started = time.time()
        deadline = time.monotonic() + int(inputs.get("poll_timeout_seconds", 900))
        task_ids: dict[str, str] = {}
        credits_spent = 0

        try:
            mesh_options = self._mesh_options(inputs)
            if operation == "text_to_3d":
                preview_payload = {"mode": "preview", "prompt": inputs["prompt"], **mesh_options}
                task_ids["preview"] = _create_task(_TEXT_PATH, preview_payload, headers)
                credits_spent += _credits(operation, mesh_options["ai_model"], False)
                task = _wait_for_task(_TEXT_PATH, task_ids["preview"], headers, deadline)
                final_id = task_ids["preview"]
                if texture:
                    refine_payload: dict[str, Any] = {
                        "mode": "refine",
                        "preview_task_id": task_ids["preview"],
                        "enable_pbr": enable_pbr,
                        "target_formats": ["glb"],
                    }
                    if inputs.get("texture_prompt"):
                        refine_payload["texture_prompt"] = inputs["texture_prompt"]
                    task_ids["refine"] = _create_task(_TEXT_PATH, refine_payload, headers)
                    credits_spent += _TEXTURE_CREDITS
                    task = _wait_for_task(_TEXT_PATH, task_ids["refine"], headers, deadline)
                    final_id = task_ids["refine"]
            else:
                payload: dict[str, Any] = {**mesh_options, "should_texture": texture}
                if texture:
                    payload["enable_pbr"] = enable_pbr
                    if inputs.get("texture_prompt"):
                        payload["texture_prompt"] = inputs["texture_prompt"]
                if operation == "image_to_3d":
                    path = _IMAGE_PATH
                    payload["image_url"] = _image_reference(inputs.get("image_url"), inputs.get("image_path"))
                else:
                    path = _MULTI_IMAGE_PATH
                    urls = inputs.get("image_urls") or []
                    paths = inputs.get("image_paths") or []
                    payload["image_urls"] = (
                        [_image_reference(url, None) for url in urls]
                        or [_image_reference(None, item) for item in paths]
                    )
                task_ids["generate"] = _create_task(path, payload, headers)
                credits_spent += _credits(operation, mesh_options["ai_model"], texture)
                task = _wait_for_task(path, task_ids["generate"], headers, deadline)
                final_id = task_ids["generate"]

            output.parent.mkdir(parents=True, exist_ok=True)
            _download_glb(_glb_url(task, final_id), output)
            manifest = output.with_suffix(".provenance.json")
            manifest.write_text(json.dumps({
                "version": "1.0",
                "provider": "meshy",
                "model": mesh_options["ai_model"],
                "operation": operation,
                "task_ids": task_ids,
                "prompt": inputs.get("prompt"),
                "texture_prompt": inputs.get("texture_prompt"),
                "parameters": {**mesh_options, "texture": texture, "enable_pbr": enable_pbr},
                "credits": credits_spent,
                "source_url": "https://docs.meshy.ai/en/api/" + operation.replace("_", "-"),
                "output": str(output),
            }, indent=2), encoding="utf-8")
        except Exception as exc:
            detail = str(exc) if isinstance(exc, _MeshyError) else f"{type(exc).__name__}: {exc}"
            paid = ""
            if task_ids:
                listed = ", ".join(f"{step} {task_id}" for step, task_id in task_ids.items())
                paid = (
                    f" Meshy task(s) already created: {listed} (about {credits_spent} credits). "
                    "Their results stay available in the Meshy dashboard; do not resubmit before checking."
                )
            return ToolResult(
                success=False,
                error=f"Meshy 3D generation failed: {detail}.{paid}",
                data={"provider": "meshy", "operation": operation, "task_ids": task_ids, "credits": credits_spent},
                cost_usd=round(credits_spent * _USD_PER_CREDIT, 3),
                duration_seconds=round(time.time() - started, 2),
            )

        return ToolResult(
            success=True,
            data={
                "provider": "meshy",
                "model": mesh_options["ai_model"],
                "operation": operation,
                "output": str(output),
                "task_ids": task_ids,
                "credits": credits_spent,
            },
            artifacts=[str(output), str(manifest)],
            cost_usd=round(credits_spent * _USD_PER_CREDIT, 3),
            duration_seconds=round(time.time() - started, 2),
            model=mesh_options["ai_model"],
        )
