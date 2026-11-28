from pathlib import Path
import sys


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path = [item for item in sys.path if item != str(SRC_ROOT)]
sys.path.insert(0, str(SRC_ROOT))
sys.modules.pop("config", None)

import processor


def test_get_font_path_falls_back_to_linux_noto_cjk_font(tmp_path, monkeypatch):
    noto_font = tmp_path / "NotoSansCJK-Regular.ttc"
    noto_font.write_bytes(b"placeholder")
    monkeypatch.setattr(processor, "FONT_DIR", str(tmp_path))

    assert processor._get_font_path("微软雅黑") == str(noto_font)


def test_get_font_path_searches_nested_linux_font_dirs(tmp_path, monkeypatch):
    noto_dir = tmp_path / "opentype" / "noto"
    noto_dir.mkdir(parents=True)
    noto_font = noto_dir / "NotoSansCJK-Regular.ttc"
    noto_font.write_bytes(b"placeholder")
    monkeypatch.setattr(processor, "FONT_DIR", str(tmp_path))

    assert processor._get_font_path("微软雅黑") == str(noto_font)


def test_get_font_path_resolves_source_han_sans_cn(tmp_path, monkeypatch):
    font = tmp_path / "SourceHanSansCN-Regular.otf"
    font.write_bytes(b"placeholder")
    monkeypatch.setattr(processor, "FONT_DIR", str(tmp_path))

    assert processor._get_font_path("Source Han Sans CN") == str(font)
