from pathlib import Path
import sys

from PIL import Image
import pytest
import requests


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cli
import processor


def _make_image(path: Path) -> Path:
    Image.new("RGB", (100, 60), "white").save(path)
    return path


def test_cli_normal_conversion(monkeypatch, tmp_path):
    src = _make_image(tmp_path / "slide.png")
    out = tmp_path / "out.pptx"
    captured = {}

    def fake_process_file(input_path, output_path, **kwargs):
        captured["input_path"] = input_path
        captured["output_path"] = output_path
        captured["kwargs"] = kwargs
        return 1

    monkeypatch.setattr(cli, "process_file", fake_process_file)

    rc = cli.run_cli([str(src), "-o", str(out)])

    assert rc == 0
    assert captured["input_path"] == str(src)
    assert captured["output_path"] == str(out)
    assert captured["kwargs"]["pdf_dpi"] == 200
    assert captured["kwargs"]["pdf_max_long_edge_px"] == 4096
    assert captured["kwargs"]["background_image_format"] == "jpeg"
    assert captured["kwargs"]["ocr_textbox_merge_beta"] is False
    assert captured["kwargs"]["ai_background_mode"] == "off"
    assert captured["kwargs"]["ai_image_removal_config"] is None
    assert captured["kwargs"]["remove_notebooklm_watermark"] is True


def test_cli_normal_hd_conversion(monkeypatch, tmp_path):
    src = _make_image(tmp_path / "slide.png")
    out = tmp_path / "out_hd.pptx"
    captured = {}

    monkeypatch.setattr(cli, "process_file", lambda *args, **kwargs: captured.update(kwargs) or 1)

    rc = cli.run_cli([str(src), "--hd", "-o", str(out)])

    assert rc == 0
    assert captured["pdf_dpi"] == 300
    assert captured["pdf_max_long_edge_px"] == 6000
    assert captured["background_image_format"] == "png"


def test_cli_textbox_merge_rule_only_and_llm(monkeypatch, tmp_path):
    src = _make_image(tmp_path / "slide.png")
    out = tmp_path / "out_merged.pptx"
    calls = []

    monkeypatch.setattr(cli, "process_file", lambda *args, **kwargs: calls.append(kwargs) or 1)

    assert cli.run_cli([str(src), "--merge-textboxes", "--llm-merge-mode", "rule_only", "-o", str(out)]) == 0
    assert calls[0]["ocr_textbox_merge_beta"] is True
    assert calls[0]["llm_merge_config"] == {"merge_mode": "rule_only"}

    assert (
        cli.run_cli(
            [
                str(src),
                "--merge-textboxes",
                "--llm-merge-mode",
                "full_page_vision_llm",
                "--llm-base-url",
                "https://api.example.test/v1",
                "--llm-api-key",
                "sk-llm",
                "--llm-model",
                "gpt-4o-mini",
                "--llm-vision-model",
                "gpt-4o",
                "-o",
                str(out),
            ]
        )
        == 0
    )
    assert calls[1]["ocr_textbox_merge_beta"] is True
    assert calls[1]["llm_merge_config"] == {
        "merge_mode": "full_page_vision_llm",
        "api_key": "sk-llm",
        "base_url": "https://api.example.test/v1",
        "model": "gpt-4o-mini",
        "vision_model": "gpt-4o",
    }


@pytest.mark.parametrize("clean_mode,expected_cap", [("standard", 4096), ("hd_4k", 6000)])
def test_cli_ai_clean_mode_passes_openai_compatible_config(monkeypatch, tmp_path, clean_mode, expected_cap):
    src = _make_image(tmp_path / "slide.png")
    out = tmp_path / "out_clean.pptx"
    captured = {}

    monkeypatch.setattr(cli, "process_file", lambda *args, **kwargs: captured.update(kwargs) or 1)

    rc = cli.run_cli(
        [
            str(src),
            "--clean-mode",
            clean_mode,
            "--ai-base-url",
            "https://api.example.test/v1",
            "--ai-api-key",
            "sk-ai",
            "--ai-model",
            "my-edit-model",
            "-o",
            str(out),
        ]
    )

    assert rc == 0
    assert captured["ai_background_mode"] == clean_mode
    assert captured["pdf_max_long_edge_px"] == expected_cap
    assert captured["ai_image_removal_config"] == {
        "enabled": True,
        "api_key": "sk-ai",
        "base_url": "https://api.example.test/v1",
        "model": "my-edit-model",
        "openai_size": "auto",
    }


def test_cli_ai_clean_mode_requires_api_key(monkeypatch, tmp_path):
    src = _make_image(tmp_path / "slide.png")
    monkeypatch.delenv("AI_REMOVAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(SystemExit) as exc:
        cli.run_cli([str(src), "--clean-mode", "standard"])

    assert exc.value.code != 0


def test_cli_watermark_only_mode(monkeypatch, tmp_path):
    src = _make_image(tmp_path / "slide.png")
    out = tmp_path / "out_wm.pptx"
    captured = {}

    monkeypatch.setattr(
        cli,
        "process_watermark_only_file",
        lambda input_path, output_path, **kwargs: captured.update({"input": input_path, "output": output_path, **kwargs}) or 1,
    )

    rc = cli.run_cli([str(src), "--watermark-only", "-o", str(out)])

    assert rc == 0
    assert captured["input"] == str(src)
    assert captured["output"] == str(out)
    assert captured["background_image_format"] == "png"


@pytest.mark.parametrize("mode", ["standard", "hd_4k"])
def test_clean_requires_explicit_model_from_cli_or_env(monkeypatch, tmp_path, capsys, mode):
    src = _make_image(tmp_path / "slide.png")
    monkeypatch.setenv("AI_REMOVAL_API_KEY", "example")
    monkeypatch.delenv("AI_REMOVAL_MODEL", raising=False)
    with pytest.raises(SystemExit) as error:
        cli.run_cli([str(src), "--clean-mode", mode])
    assert error.value.code == 2
    assert "AI_REMOVAL_MODEL" in capsys.readouterr().err
    monkeypatch.setenv("AI_REMOVAL_MODEL", "my-edit-model")
    args = cli.build_parser().parse_args([str(src), "--clean-mode", mode])
    assert cli._build_ai_config(args)["model"] == "my-edit-model"


def test_rule_only_merges_locally_with_llm_enabled_and_keys_present(monkeypatch, tmp_path):
    from pptx import Presentation
    from llm_textbox_merge import get_llm_merge_decider

    src = tmp_path / "slide.png"
    Image.new("RGB", (400, 300), "white").save(src)
    out = tmp_path / "merged.pptx"
    monkeypatch.setenv("OCR_TEXTBOX_MERGE_LLM_ENABLED", "true")
    monkeypatch.setenv("OCR_TEXTBOX_MERGE_LLM_API_KEY", "example")
    monkeypatch.setenv("OPENAI_API_KEY", "example")
    assert get_llm_merge_decider({"merge_mode": "rule_only", "api_key": "example"}) is None
    monkeypatch.setattr(requests.Session, "request", lambda *a, **kw: pytest.fail("unexpected network request"))
    boxes = [
        {"text": word, "x": 20, "y": y, "width": 120, "height": 20, "font_size": 12, "font_color": "#111111"}
        for word, y in [("First", 30), ("Second", 55)]
    ]
    region = {"id": "r1", "label": "text", "x": 0, "y": 0, "width": 220, "height": 120}
    monkeypatch.setattr(processor, "detect_text_regions", lambda *a, **kw: boxes)
    monkeypatch.setattr(processor, "detect_layout_regions", lambda image: [region])
    monkeypatch.setattr(processor, "call_inpaint_api", lambda image, mask, **kw: image)
    assert cli.run_cli([str(src), "--merge-textboxes", "--llm-merge-mode", "rule_only", "-o", str(out)]) == 0
    texts = [shape.text for shape in Presentation(out).slides[0].shapes if shape.has_text_frame]
    assert len(texts) == 1 and texts[0].splitlines() == ["First", "Second"]


@pytest.mark.parametrize("flags", [[], ["--hd"], ["--watermark-only"]])
def test_local_removal_failure_exits_with_page_number(monkeypatch, tmp_path, capsys, flags):
    src = tmp_path / "slides.pdf"
    src.touch()
    out = tmp_path / "out.pptx"
    box = {"text": "text", "x": 10, "y": 20, "width": 40, "height": 18}
    images = [Image.new("RGB", (400, 300), value) for value in ("white", "black")]
    monkeypatch.setattr(processor, "pdf_to_images", lambda *a, **kw: [(i, 2, im, None) for i, im in enumerate(images)])
    monkeypatch.setattr(processor, "_iter_watermark_only_input_pages",
                        lambda *a, **kw: [(i, 2, im, None, im) for i, im in enumerate(images)])
    monkeypatch.setattr(processor, "detect_text_regions", lambda *a, **kw: [box])
    monkeypatch.setattr(processor, "_find_bottom_right_notebooklm_watermark_box", lambda im: box)
    monkeypatch.setattr(processor, "call_inpaint_api",
                        lambda im, mask, **kw: im if im.getpixel((0, 0))[0] else None)
    assert cli.run_cli([str(src), *flags, "-o", str(out)]) == 1
    output = capsys.readouterr()
    assert "第 2/2 页" in output.err and "IOPaint" in output.err
    assert "Done:" not in output.out
    assert not out.exists()
