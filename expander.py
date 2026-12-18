"""Conditional, ephemeral prompt expansion for short MOSS prompts.

Detailed prompts are used raw (expansion changed the Sonic composition for
the worse in testing). Short prompts are rewritten once by an ephemeral
MLX-LM subprocess running Qwen3.5-9B from the local HF cache; no resident
LLM server is kept alive. Any failure falls back to the raw prompt.
"""

import json
import logging
import os
import re
import subprocess
import tempfile
import uuid

import config
from _proc import terminate_process_group

logger = logging.getLogger("white_crane.expander")


def _parse_expansion(content: str) -> str:
    content = content.strip()
    # Strip any thinking blocks if the template produced them.
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    if content.startswith("```"):
        lines = content.splitlines()
        content = "\n".join(lines[1:-1]).strip() if len(lines) > 2 else content
    try:
        expanded = json.loads(content).get("expanded_caption", "")
        if isinstance(expanded, str) and expanded.strip():
            return expanded.strip()
    except (ValueError, AttributeError):
        pass
    # Tolerate malformed JSON where the model escaped the opening quote
    # (e.g. {"expanded_caption": \"A pirate ...\"}).
    match = re.search(
        r'"expanded_caption"\s*:\s*\\?"((?:\\.|[^"\\])*)', content, re.S
    )
    if match:
        raw = match.group(1)
        raw = re.sub(
            r"\\(.)",
            lambda m: {"n": "\n", "t": "\t", "r": "\r"}.get(m.group(1), m.group(1)),
            raw,
            flags=re.S,
        ).strip()
        for suffix in ('"}', '"', "}"):
            if raw.endswith(suffix):
                raw = raw[: -len(suffix)].strip()
                break
        if raw:
            return raw
    raise ValueError(f"unparseable expansion: {content[:200]!r}")


def maybe_expand_prompt(prompt: str):
    """Return (prompt, used). Only short prompts are expanded."""
    if not config.EXPANDER_ENABLED:
        return prompt, False
    if len(prompt.split()) >= config.EXPANDER_MAX_WORDS:
        return prompt, False

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    token = uuid.uuid4().hex
    request_path = os.path.join(config.OUTPUT_DIR, f".expand-{token}.json")
    output_path = os.path.join(config.OUTPUT_DIR, f".expand-{token}.txt")
    try:
        with open(request_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "prompt": prompt,
                    "output_path": output_path,
                    "model": config.EXPANDER_MODEL,
                    "max_tokens": config.EXPANDER_MAX_TOKENS,
                },
                fh,
            )
        proc = subprocess.Popen(
            [config.EXPANDER_PYTHON, config.EXPANDER_WORKER_SCRIPT, "--request", request_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _, stderr = proc.communicate(timeout=config.EXPANDER_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            terminate_process_group(proc)
            logger.warning("Ephemeral prompt expansion timed out; using raw prompt")
            raise RuntimeError("expander timed out") from exc
        if proc.returncode != 0 or not os.path.isfile(output_path):
            raise RuntimeError(
                f"expander exited {proc.returncode}: {(stderr or '').strip()[-500:]}"
            )
        expanded = _parse_expansion(
            open(output_path, encoding="utf-8").read()
        )
        logger.info("Expanded short prompt (%d words) via ephemeral MLX-LM", len(prompt.split()))
        return expanded, True
    except Exception as exc:
        logger.warning("Prompt expansion failed; using raw prompt: %s", exc)
        return prompt, False
    finally:
        for path in (request_path, output_path):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
