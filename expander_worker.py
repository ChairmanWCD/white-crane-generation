"""Ephemeral Qwen prompt-expansion worker (run in .venv-moss, exits after one job)."""

import argparse
import json
import time
from pathlib import Path

SYSTEM_PROMPT = """You expand short image prompts into a single detailed English caption for an image model. Rewrite the input into one fluent paragraph describing one coherent image.

Rules:
- Preserve every hard fact: subject, identity, counts, named entities, colors, style, medium, orientation, exact quoted wording.
- Words in the input are subject description, NOT text to appear in the image, unless explicitly asked for text. Never invent lettering, signs, logos, watermarks, or captions when none was requested.
- If exact on-image text is requested, keep it exact and state where it appears.
- Add concrete visible specifics: features, expression, pose, clothing, materials, placement, environment, lighting, camera/lens, depth of field, palette, texture.
- Keep the subject count exactly as requested; background details are supporting, not competing main subjects.
- Do not use vague filler adjectives. Describe what is physically visible.
- Output ONLY one JSON object with exactly one key: {"expanded_caption": "..."}. No markdown, no explanation, no other keys. Escape any quotes inside the caption."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))

    t0 = time.time()
    from huggingface_hub import snapshot_download
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model_path = snapshot_download(request["model"])
    model, tokenizer = load(model_path)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request["prompt"]},
    ]
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    output = generate(
        model,
        tokenizer,
        prompt_text,
        max_tokens=int(request.get("max_tokens", 700)),
        sampler=make_sampler(temp=0.3),
        verbose=False,
    )
    Path(request["output_path"]).write_text(output, encoding="utf-8")
    print(f"expander done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
