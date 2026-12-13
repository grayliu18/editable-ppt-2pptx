# Editable PPT · 2pptx

[简体中文](README.md) | **English**

Convert slide screenshots, scanned PDFs, and NotebookLM exports to PowerPoint (PPTX). **The open-source edition makes only the text editable.** It uses OCR to rebuild text boxes in their original positions and approximates the original font size, color, and alignment. Charts, icons, and illustrations stay in the slide background.

Use the open-source edition to fix a heading or label. To move an icon separately from its background, try the paid **Full-element** mode on [2pptx.com](https://2pptx.com/).

[Compare three conversions of the same slide](https://2pptx.com/blog/screenshot-to-editable-powerpoint#hide-clipboard) to see what stays visible when you hide the clipboard illustration. In this [19-second PowerPoint demo](https://2pptx.com/blog/move-one-object-in-a-powerpoint-image#watch), we move a cat along a windowsill and edit a label without moving its icon.

## Choose a conversion mode

| What you need | Option | Result |
| --- | --- | --- |
| Edit text on a simple background | Standard (default) | Local OCR detects text, IOPaint erases it, and PowerPoint text boxes take its place. PDFs render at 200 DPI by default with JPEG backgrounds. |
| Keep small text and fine lines sharp | `--hd` | PDFs render at 300 DPI, capped at 6000 pixels on the long edge, with lossless PNG backgrounds. |
| Edit several lines as a paragraph | `--merge-textboxes --llm-merge-mode rule_only` | Local layout analysis and rules merge related text boxes. You can combine merging with HD or AI clean mode. |
| Remove text from gradients, textures, or illustrations | `--clean-mode standard` | Your image edit model generates a clean background beneath editable text. Small details may differ from the source. |
| Remove only a notebook watermark | `--watermark-only` | Detects NotebookLM or Gemini Notebook watermarks in the bottom-right corner. Exports image-only slides with the other text preserved in the image. |

## Install

Use Python 3.10 or later and choose a version supported by PaddlePaddle. Run the following commands from the repository root.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Standard, standard HD, and watermark-only conversion use local IOPaint for erasure. Run this command in the Python environment that will host IOPaint.

```bash
python -m pip install iopaint
```

For a separate IOPaint environment, set `IOPAINT_PYTHON` in `.env` to its Python executable. For CPU processing, set `IOPAINT_DEVICE=cpu`. If IOPaint is already running locally on port 8080, set `IOPAINT_AUTO_START=false`. Paddle may download OCR and layout models on first use. [Example configuration](.env.example)

## Convert a file

Pass one PDF or one PNG, JPG, JPEG, WebP, or BMP image per command. A multi-page PDF produces one presentation with a slide for each page.

```bash
python cli.py slides.pdf -o slides.pptx
python cli.py slide.png --hd -o slide-hd.pptx
python cli.py slides.pdf --merge-textboxes --llm-merge-mode rule_only -o merged.pptx
python cli.py notebook.pdf --watermark-only -o notebook-clean.pptx
```

### Optional model-assisted merging

`rule_only` makes all merge decisions locally, even when LLM credentials are set. For model-assisted merging, set `OCR_TEXTBOX_MERGE_LLM_API_KEY`, `OCR_TEXTBOX_MERGE_LLM_MODEL`, and optionally `OCR_TEXTBOX_MERGE_LLM_BASE_URL` in `.env`. The first command sends candidate text lines to the model. The second also sends a page image and requires `OCR_TEXTBOX_MERGE_LLM_VISION_MODEL`.

```bash
python cli.py slides.pdf --merge-textboxes --llm-merge-mode candidate_llm -o merged-ai.pptx
python cli.py slides.pdf --merge-textboxes --llm-merge-mode full_page_vision_llm -o merged-vision.pptx
```

### AI clean mode and local 4K upscaling

Set `AI_REMOVAL_API_KEY` and the ID of an image edit model available to your account, `AI_REMOVAL_MODEL`, in `.env`. Set `AI_REMOVAL_BASE_URL` to use another OpenAI-compatible service. Each page image is sent to the configured service through the standard `images/edits` endpoint. Override the model for a single run with `--ai-model`.

```bash
python cli.py slides.pdf --clean-mode standard -o clean.pptx
python cli.py slides.pdf --hd --clean-mode hd_4k -o clean-4k.pptx
```

The second command upscales the edited background locally. Install the runtime and weights for your platform first.

- **Windows** uses Upscayl. Place `upscayl-bin.exe` in `upscayl/bin/` and the `.bin` and `.param` files for `RealESRGAN_General_WDN_x4_v3` in `upscayl/models/`. To use other locations, set `UPSCAYL_EXECUTABLE_PATH` and `UPSCAYL_MODEL_PATH`. [Upscayl models](https://github.com/upscayl/custom-models)
- **Linux CUDA** uses Real-ESRGAN. Use a Python environment with CUDA-enabled PyTorch and Real-ESRGAN, and place `realesr-general-wdn-x4v3.pth` in `realesrgan/weights/`. To use other locations, set `REALESRGAN_CUDA_PYTHON`, `REALESRGAN_CUDA_SITE_PACKAGES`, and `REALESRGAN_CUDA_MODEL_PATH`. [Real-ESRGAN weights](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0)

If erasure or upscaling fails, the CLI reports the source page number, failed operation, and cause on stderr, then exits with status 1. It writes the presentation after all pages have been processed successfully.

## Help and tests

```bash
python cli.py --help
python -m pip install pytest
python -m pytest -q
```

## License

The 2pptx source code uses the MIT License. The bundled PowerPoint template and conversion dependencies have their own terms. [MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
