# 可编辑 PPT · 2pptx

**简体中文** | [English](README.en.md)

把幻灯片截图、扫描版 PDF 或 NotebookLM 导出的页面转成 PowerPoint（PPTX）。**开源版只支持编辑文字。** 2pptx 通过 OCR 识别文字，在原位置重建文本框，尽量保留字号、颜色和对齐方式。图表、图标和插画保留在背景图中。

只改标题或标签，用开源版即可。想把图标从底图里单独挪出来，可以用 [2pptx 官网](https://2pptx.com/zh/)的付费「全元素可编辑」模式。

[对照同一页的三种转换结果](https://2pptx.com/zh/blog/screenshot-to-editable-powerpoint#hide-clipboard)，看隐藏剪贴板后还有哪些内容留在原位。[19 秒 PowerPoint 演示](https://2pptx.com/zh/blog/move-one-object-in-a-powerpoint-image#watch)里，我们把窗边的猫往右挪了约 2.4 厘米，再改了标题下的一行字。

## 选哪种转换方式

| 你的需求 | 用法 | 导出效果 |
| --- | --- | --- |
| 修改简单背景上的文字 | 普通转换（默认） | 本地 OCR 识字，IOPaint 擦除原字，叠加可编辑文本框。PDF 默认按 200 DPI 渲染，背景以 JPEG 保存。 |
| 保留小字和细线的清晰度 | `--hd` | PDF 按 300 DPI 渲染，长边上限 6000 像素，背景以 PNG 无损保存。 |
| 把多行正文当成一段来改 | `--merge-textboxes --llm-merge-mode rule_only` | 在本地按版面和规则合并相关文本框，可与高清或无痕模式搭配。 |
| 处理渐变、纹理或插画上的文字 | `--clean-mode standard` | 用你指定的图像编辑模型生成去字背景，叠加可编辑文字。生成结果中的细节可能与原图略有差异。 |
| 只去掉右下角的笔记工具水印 | `--watermark-only` | 检测 NotebookLM 或 Gemini Notebook 水印，按图片页导出 PPTX，其余文字保留在图中。 |

## 安装

准备 Python 3.10 或更高版本，并选择 PaddlePaddle 支持的 Python 版本。从仓库根目录运行以下命令。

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

普通转换、普通高清和仅去水印使用本地 IOPaint 擦字。在运行 IOPaint 的 Python 环境中执行以下命令。

```bash
python -m pip install iopaint
```

使用独立的 IOPaint 环境时，在 `.env` 中将 `IOPAINT_PYTHON` 设为该环境的 Python 可执行文件路径。使用 CPU 时，设置 `IOPAINT_DEVICE=cpu`。如果已在本机 8080 端口启动 IOPaint，可设置 `IOPAINT_AUTO_START=false`。Paddle 首次运行时可能需要下载 OCR 和版面模型。[配置示例](.env.example)

## 转换示例

每次传入一份 PDF 或一张 PNG、JPG、JPEG、WebP、BMP 图片。多页 PDF 会生成一个含多张幻灯片的 PPTX。

```bash
python cli.py slides.pdf -o slides.pptx
python cli.py slide.png --hd -o slide-hd.pptx
python cli.py slides.pdf --merge-textboxes --llm-merge-mode rule_only -o merged.pptx
python cli.py notebook.pdf --watermark-only -o notebook-clean.pptx
```

### 可选的模型辅助合并

`rule_only` 始终在本地决定如何分段，即使环境中已经配置了 LLM 密钥。需要模型辅助时，在 `.env` 中设置 `OCR_TEXTBOX_MERGE_LLM_API_KEY`、`OCR_TEXTBOX_MERGE_LLM_MODEL` 和可选的 `OCR_TEXTBOX_MERGE_LLM_BASE_URL`。下面的第一条命令会将候选文本行发给模型。第二条还会发送页面图像，需另设 `OCR_TEXTBOX_MERGE_LLM_VISION_MODEL`。

```bash
python cli.py slides.pdf --merge-textboxes --llm-merge-mode candidate_llm -o merged-ai.pptx
python cli.py slides.pdf --merge-textboxes --llm-merge-mode full_page_vision_llm -o merged-vision.pptx
```

### 无痕转换与 4K 放大

在 `.env` 中填写自己的 `AI_REMOVAL_API_KEY` 和有权使用的图像编辑模型 ID `AI_REMOVAL_MODEL`。使用其他 OpenAI 兼容服务时，填写 `AI_REMOVAL_BASE_URL`。每页图像通过标准 `images/edits` 接口发送至指定服务。单次运行也可用 `--ai-model` 指定模型。

```bash
python cli.py slides.pdf --clean-mode standard -o clean.pptx
python cli.py slides.pdf --hd --clean-mode hd_4k -o clean-4k.pptx
```

第二条命令在 AI 去字后使用本地模型放大背景，需要先准备对应运行环境和权重。

- **Windows** 使用 Upscayl。将 `upscayl-bin.exe` 放在 `upscayl/bin/`，将 `RealESRGAN_General_WDN_x4_v3` 的 `.bin` 和 `.param` 文件放在 `upscayl/models/`。也可以设置 `UPSCAYL_EXECUTABLE_PATH` 和 `UPSCAYL_MODEL_PATH`。[Upscayl 模型](https://github.com/upscayl/custom-models)
- **Linux CUDA** 使用 Real-ESRGAN。准备可运行 CUDA PyTorch 和 Real-ESRGAN 的 Python 环境，将 `realesr-general-wdn-x4v3.pth` 放在 `realesrgan/weights/`。也可以设置 `REALESRGAN_CUDA_PYTHON`、`REALESRGAN_CUDA_SITE_PACKAGES` 和 `REALESRGAN_CUDA_MODEL_PATH`。[Real-ESRGAN 权重](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0)

去字或放大失败时，CLI 会在标准错误中给出原文件页码、失败步骤和原因，并以状态码 1 退出。PPTX 在各页处理成功后写入。

## 帮助与测试

```bash
python cli.py --help
python -m pip install pytest
python -m pytest -q
```

## 许可证

2pptx 源码使用 MIT 许可证。随附的 PowerPoint 模板和转换依赖适用各自的许可条款。[MIT 许可证](LICENSE) · [第三方许可说明](THIRD_PARTY_NOTICES.md)
