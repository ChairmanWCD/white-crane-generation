# Reference: MiniMax H3 Image 20 MP ComfyUI workflow

`Minimax-H3-Image-20MP.json` is the community workflow discussed in
[r/StableDiffusion](https://www.reddit.com/r/StableDiffusion/comments/1xt9ocv/minimax_h3_image_20mp_workflow/).
It is stored here for reference only — this server does not run ComfyUI.

- Workflow ID: `4b9e7b3f-522d-417a-a84d-3122532d046b` (revision 0, 208,766 bytes)
- Mirror: [Hugging Face bucket](https://huggingface.co/buckets/n8te0/diffusion/tree/Minimax-H3-Image-20MP)
- Requires ComfyUI 0.45.0+

## Key settings in the workflow

| Part | Setting |
|---|---|
| DiT | `minimax_h3_image_pruned_int8_convrot.safetensors` (same weights as this server) |
| Text encoder | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (same weights as this server) |
| VAE | `minimax_h3_image_vae_fp16.safetensors` |
| Sampler | `SamplerLCM`, `s_noise` 1.10 → `s_noise_end` 0.90, `noise_clip_std` 0 |
| Scheduler | `Simple`, 6 steps, denoise 1.0 (seed fixed at 77 in the pasted graph) |
| Resolution Fix | Aspect ratio + megapixels (default ~20 MP), snapped to multiples of 32: `round(sqrt(a/b*c*1000000)/32)*32`. Conditioning node shows 3872×5056 (~19.6 MP). Edit mode resizes the reference with Lanczos. |
| Prompt Expander | Separate CLIPLoader with `qwen3.8_27b_w4a8.safetensors` + `TextGenerateV2`. Rewrites the short prompt into a detailed caption and picks an aspect ratio, returned as JSON `{"expanded_caption": "...", "aspect_ratio": "..."}`. A switch chooses expanded vs raw prompt (off in the pasted graph). |
| Modes | T2I and Edit groups toggled via bypass nodes; "leave only one option enabled" |
| Output | `SaveImageAdvanced`, AVIF, CRF 18 |

## Community findings

- Sampler/scheduler values came from Kijai's testing. The author reports good overall output but says fine detail still needs work, possibly a LoRA.
- Commenters: "20 MP in resolution but barely 2–3 MP quality-wise"; noise/artifacting when zoomed; "LCM will be culprit in lower quality (but it's fast)".
- A follow-up thread about "crunchy hair and skin" found better results from **hand-written 4–5 sentence prompts**, euler/simple, 6 steps, CFG 1 — i.e. prompt quality mattered more than sampler tweaks.
- Official ComfyUI docs: the full expander is Qwen3.8-27B FP4 (`MiniMaxAI/MiniMax-H3-Image-PE`); templates ship a lighter **Qwen3.5 9B W4A8** build.
- MiniMax's own API uses `min_generation_area=4194304` (4 MP) by default, generating on a larger canvas and downsampling with LANCZOS — the same principle as this server's optional `H3_RENDER_PIXELS=4000000` path.

## Relevance to this server

- **Already adopted:** the prompt-expander idea. `h3_backend.py` calls local `qwen3.5-9b` through vLLM before generation, preserving exact quoted text and forbidding invented lettering. It costs ~20 s per image.
- **Already adopted:** render larger then downscale (optional here, 4 MP rather than 20 MP, because of the 1080p cap and Hermes' 14-minute poll limit).
- **Not adopted:** LCM `s_noise` settings — `h3-image-mlx` has no equivalent sampler option (only a fixed six-step sigma grid and an `H3_SIGMAS` override).
- **Not adopted:** 20 MP native rendering and ComfyUI Edit mode. The API exposes T2I only, with 1920×1088 as the maximum output.

Licenses: workflow/runtime code follows ComfyUI/MiniMax terms; the H3 Image weights are under the MiniMax-H3-Image Community License with territorial restrictions.
