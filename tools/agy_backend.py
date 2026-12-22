#!/usr/bin/env python3
"""Drop-in Gemini JSON caller backed by the local Antigravity CLI (`agy`).

Routes multimodal/JSON LLM calls through Daniel's Antigravity subscription quota
instead of a pay-as-you-go `GEMINI_API_KEY` (zero Google Cloud / Amex billing).
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

AGY_BIN = "/usr/local/bin/agy"

_MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
}


def map_to_agy_model(model: str, thinking_level: str | None = None) -> str:
    """Map Gemini API model names + optional thinking_level to valid `agy --model` IDs."""
    m = (model or "gemini-4-neon").strip().lower()
    lvl = (thinking_level or "").strip().lower()

    # Already a full agy model ID with effort suffix
    if re.search(r"-(low|medium|high|xhigh)$", m):
        return m

    if "flash" in m or "hydrogen" in m:
        effort = lvl if lvl in ("low", "medium", "high", "xhigh") else "low"
        return f"gemini-4-hydrogen-{effort}"
    if "carbon" in m:
        effort = lvl if lvl in ("low", "medium", "high") else "low"
        return f"gemini-4-carbon-{effort}"
    if "helium" in m:
        effort = lvl if lvl in ("low", "medium", "high", "xhigh") else "medium"
        return f"gemini-helium-{effort}"
    # Default flagship (gemini-4-neon / pro)
    effort = lvl if lvl in ("low", "medium", "high", "xhigh") else "medium"
    return f"gemini-4-neon-{effort}"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # Fallback: find outermost balanced JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from agy output: {text[:400]!r}")


def call_agy_json(
    system_prompt: str,
    user_parts: list[dict[str, Any]],
    model: str = "gemini-4-neon",
    thinking_level: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Execute a multimodal JSON prompt via `agy -p` using Antigravity quota."""
    agy_model = map_to_agy_model(model, thinking_level)
    tmp_dir = Path(tempfile.mkdtemp(prefix="agy_quota_"))
    os.chmod(tmp_dir, 0o700)
    try:
        prompt_chunks: list[str] = []
        img_paths: list[Path] = []
        for part in user_parts:
            if "text" in part:
                prompt_chunks.append(str(part["text"]))
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if inline:
                mime = (inline.get("mimeType") or inline.get("mime_type") or "image/jpeg").lower()
                ext = _MIME_EXT.get(mime, ".jpg")
                img_idx = len(img_paths) + 1
                img_path = tmp_dir / f"image_{img_idx}{ext}"
                img_path.write_bytes(base64.b64decode(inline["data"]))
                os.chmod(img_path, 0o600)
                img_paths.append(img_path)
                prompt_chunks.append(
                    f"[ATTACHED IMAGE {img_idx} — call read_file on {img_path} to inspect it]"
                )

        read_hint = (
            f"FIRST, call `read_file` on ALL {len(img_paths)} attached image file(s) listed below "
            "before answering.\n"
            if img_paths
            else ""
        )
        full_prompt = (
            "=== SYSTEM INSTRUCTIONS ===\n"
            f"{system_prompt.strip()}\n\n"
            "=== EXECUTION RULES ===\n"
            f"{read_hint}"
            "Do NOT edit files, do NOT run shell commands, do NOT invoke subagents.\n"
            "Output ONLY a single valid raw JSON object (no markdown fences, no commentary).\n\n"
            "=== USER INPUT ===\n"
            + "\n\n".join(prompt_chunks)
        )

        env = os.environ.copy()
        env["PATH"] = "/usr/local/bin:/usr/bin:/bin:" + env.get("PATH", "")

        cmd = [
            AGY_BIN,
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--model",
            agy_model,
            "--output-format",
            "json",
            f"-p={full_prompt}",
        ]

        last_err: Exception | None = None
        for attempt in range(2):
            try:
                res = subprocess.run(
                    cmd,
                    cwd=str(tmp_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                raw_out = (res.stdout or "").strip()
                parsed_cli = None
                for line in reversed(raw_out.splitlines()):
                    line = line.strip()
                    if line.startswith("{") and line.endswith("}"):
                        try:
                            parsed_cli = json.loads(line)
                            break
                        except Exception:
                            pass
                if parsed_cli and parsed_cli.get("response"):
                    return _extract_json_object(str(parsed_cli["response"]))
                if parsed_cli and parsed_cli.get("error"):
                    raise RuntimeError(f"agy error: {parsed_cli['error']}")
                if res.returncode != 0:
                    raise RuntimeError(
                        f"agy exited {res.returncode}: {(res.stderr or raw_out)[:400]}"
                    )
                return _extract_json_object(raw_out)
            except Exception as e:
                last_err = e
                if attempt == 0:
                    continue
                raise
        if last_err:
            raise last_err
        return {}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
