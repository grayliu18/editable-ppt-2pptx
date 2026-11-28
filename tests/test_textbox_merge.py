from pathlib import Path
import sys


WORKER_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))

from textbox_merge import assign_layout_region, merge_ocr_textboxes_with_layout


def box(text, x, y, width=220, height=24, **overrides):
    value = {
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "text": text,
        "font_size": 18,
        "font_name": "Arial",
        "font_color": "#222222",
        "bold": False,
        "italic": False,
        "align": "left",
    }
    value.update(overrides)
    return value


def region(label, x, y, width, height, order=1, score=0.98):
    return {
        "id": f"layout-{order}",
        "label": label,
        "score": score,
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "order": order,
    }


def test_assigns_best_layout_region_by_overlap_and_region_size():
    text_box = box("Body", 100, 120, width=100, height=30)
    large = region("text", 50, 80, 500, 200, order=1)
    tight = region("text", 90, 100, 140, 80, order=2)

    assert assign_layout_region(text_box, [large, tight]) == tight


def test_does_not_assign_when_overlap_is_weak_and_center_is_outside():
    text_box = box("Body", 100, 120, width=100, height=30)
    weak = region("text", 180, 140, 150, 120)

    assert assign_layout_region(text_box, [weak]) is None


def test_merges_body_lines_inside_same_text_region():
    boxes = [
        box("First line", 100, 100),
        box("Second line", 101, 130),
        box("Third line", 99, 160),
    ]
    regions = [region("text", 80, 80, 300, 140)]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert len(merged) == 1
    assert merged[0]["text"] == "First line\nSecond line\nThird line"
    assert merged[0]["x"] == 99
    assert merged[0]["y"] == 100
    assert merged[0]["merged_from_count"] == 3
    assert merged[0]["layout_label"] == "text"


def test_does_not_merge_across_layout_regions():
    boxes = [
        box("Left one", 100, 100),
        box("Left two", 100, 130),
        box("Right one", 500, 100),
        box("Right two", 500, 130),
    ]
    regions = [
        region("text", 80, 80, 260, 120, order=1),
        region("text", 480, 80, 260, 120, order=2),
    ]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert [item["text"] for item in merged] == [
        "Left one\nLeft two",
        "Right one\nRight two",
    ]


def test_does_not_merge_title_region():
    boxes = [
        box("Important title", 100, 40, width=300, height=30, font_size=28, bold=True),
        box("Subtitle line", 100, 80, width=260, height=24, font_size=18),
    ]
    regions = [region("doc_title", 80, 20, 360, 100)]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert [item["text"] for item in merged] == ["Important title", "Subtitle line"]


def test_does_not_merge_mixed_styles():
    boxes = [
        box("Normal line", 100, 100),
        box("Bold line", 100, 130, bold=True),
    ]
    regions = [region("text", 80, 80, 300, 100)]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert [item["text"] for item in merged] == ["Normal line", "Bold line"]


def test_merges_long_body_lines_with_noisy_bold_detection():
    boxes = [
        box("Calpain-1 mediated IkBa cleavage releases inhibited NF-kB", 100, 100, width=610, height=40, font_size=23),
        box("and translocates it into the nucleus.", 102, 142, width=410, height=34, font_size=22, bold=True),
    ]
    regions = [region("text", 80, 80, 660, 110)]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert len(merged) == 1
    assert merged[0]["text"] == (
        "Calpain-1 mediated IkBa cleavage releases inhibited NF-kB\n"
        "and translocates it into the nucleus."
    )


def test_merges_body_lines_with_small_ocr_style_noise():
    boxes = [
        box("First wrapped body line", 100, 100, font_size=22, font_color="#070706", align="right"),
        box("Second wrapped body line", 101, 137, font_size=25, font_color="#080808", align="left"),
        box("Third short line", 100, 158, width=120, font_size=22, font_color="#050505", align="left"),
    ]
    regions = [region("text", 80, 80, 760, 140)]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert len(merged) == 1
    assert merged[0]["text"] == "First wrapped body line\nSecond wrapped body line\nThird short line"
    assert merged[0]["merged_from_count"] == 3


def test_merges_short_trailing_body_line_with_font_size_noise():
    boxes = [
        box("NF-kB promotes inflammatory factors", 100, 100, width=460, font_size=22),
        box("CCL3 CSF3 CXCL3 transcription levels", 100, 139, width=470, font_size=25),
        box("increase.", 100, 178, width=95, font_size=20),
    ]
    regions = [region("text", 80, 80, 560, 160)]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert len(merged) == 1
    assert merged[0]["text"] == (
        "NF-kB promotes inflammatory factors\n"
        "CCL3 CSF3 CXCL3 transcription levels\n"
        "increase."
    )


def test_merges_same_line_ocr_fragments_inside_image_region():
    boxes = [
        box("IL-6", 100, 100, width=63, height=30, font_size=23),
        box("mRNA", 152, 99, width=103, height=32, font_size=23),
    ]
    regions = [region("image", 80, 80, 260, 80)]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert len(merged) == 1
    assert merged[0]["text"] == "IL-6 mRNA"


def test_llm_decider_can_promote_soft_candidates_that_rules_skip():
    boxes = [
        box("接收Query,基于TF-IDF", 953, 786, width=438, height=47, font_size=31, font_color="#23885a"),
        box("/BM25算法匹配关键词", 956, 843, width=413, height=41, font_size=29, bold=True, font_color="#222222"),
        box("(如Alexander和", 979, 894, width=291, height=47, font_size=29, font_color="#222222"),
        box("Diogenes)。", 954, 950, width=228, height=49, font_size=28, align="center", font_color="#222222"),
        box("将检索到的块作为上下", 1711, 788, width=392, height=41, font_size=28, bold=True, font_color="#2f6fcb"),
        box("文增强Prompt,LLM", 1710, 840, width=379, height=48, font_size=31, font_color="#222222"),
        box("生成附带引用的回答。", 1711, 897, width=371, height=43, font_size=27, bold=True, font_color="#222222"),
    ]
    regions = [
        region("text", 947, 783, 444, 217, order=1),
        region("text", 1705, 783, 401, 161, order=2),
    ]

    strict = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)
    assert len(strict) > 2

    def fake_llm_decider(candidates):
        groups = []
        for candidate in candidates:
            by_text = {line["text"]: line["id"] for line in candidate["lines"]}
            if "接收Query,基于TF-IDF" in by_text:
                groups.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "line_ids": [
                            by_text["接收Query,基于TF-IDF"],
                            by_text["/BM25算法匹配关键词"],
                            by_text["(如Alexander和"],
                            by_text["Diogenes)。"],
                        ],
                    }
                )
            if "将检索到的块作为上下" in by_text:
                groups.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "line_ids": [
                            by_text["将检索到的块作为上下"],
                            by_text["文增强Prompt,LLM"],
                            by_text["生成附带引用的回答。"],
                        ],
                    }
                )
        return groups

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=fake_llm_decider,
    )

    assert [item["text"] for item in merged] == [
        "接收Query,基于TF-IDF\n/BM25算法匹配关键词\n(如Alexander和\nDiogenes)。",
        "将检索到的块作为上下\n文增强Prompt,LLM\n生成附带引用的回答。",
    ]
    assert all(item.get("merge_strategy") == "llm_assisted_ocr_textbox_merge" for item in merged)
    assert merged[0]["rich_text_lines"][0][0]["font_color"] == "#23885a"
    assert merged[0]["rich_text_lines"][1][0]["font_color"] == "#222222"
    assert merged[0]["rich_text_lines"][1][0]["bold"] is True
    assert merged[1]["rich_text_lines"][0][0]["font_color"] == "#2f6fcb"
    assert merged[1]["rich_text_lines"][2][0]["bold"] is True


def test_llm_candidates_allow_overlapping_wrapped_line_boxes():
    boxes = [
        box("Long message line one wraps in the chat bubble", 100, 100, width=520, height=92),
        box("line two continues the same paragraph", 102, 154, width=500, height=92, bold=True),
        box("line three is still the same paragraph", 104, 208, width=505, height=92),
    ]
    regions = [region("text", 80, 80, 580, 260)]
    seen_candidates = []

    def fake_llm_decider(candidates):
        seen_candidates.extend(candidates)
        candidate = candidates[0]
        return [
            {
                "candidate_id": candidate["candidate_id"],
                "line_ids": [line["id"] for line in candidate["lines"]],
            }
        ]

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=fake_llm_decider,
    )

    assert len(seen_candidates) == 1
    assert [line["text"] for line in seen_candidates[0]["lines"]] == [
        "Long message line one wraps in the chat bubble",
        "line two continues the same paragraph",
        "line three is still the same paragraph",
    ]
    assert len(merged) == 1
    assert merged[0]["merge_strategy"] == "llm_assisted_ocr_textbox_merge"
    assert merged[0]["text"] == (
        "Long message line one wraps in the chat bubble\n"
        "line two continues the same paragraph\n"
        "line three is still the same paragraph"
    )


def test_llm_candidates_follow_visual_columns_when_layout_region_is_broad():
    boxes = [
        box("Left heading", 100, 100, width=240, height=60, font_size=36, bold=True),
        box("Right heading", 520, 100, width=260, height=60, font_size=36, bold=True),
        box("Left explanation one", 100, 180, width=320, height=42),
        box("Right explanation one", 520, 180, width=340, height=42),
        box("Left explanation two", 100, 230, width=300, height=42),
        box("Right explanation two", 520, 230, width=310, height=42),
    ]
    regions = [region("text", 80, 80, 820, 250)]
    seen_candidates = []

    def fake_llm_decider(candidates):
        seen_candidates.extend(candidates)
        groups = []
        for candidate in candidates:
            by_text = {line["text"]: line["id"] for line in candidate["lines"]}
            if "Right explanation one" in by_text and "Right explanation two" in by_text:
                groups.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "line_ids": [
                            by_text["Right explanation one"],
                            by_text["Right explanation two"],
                        ],
                    }
                )
        return groups

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=fake_llm_decider,
    )

    assert any(
        [line["text"] for line in candidate["lines"]] == [
            "Right heading",
            "Right explanation one",
            "Right explanation two",
        ]
        for candidate in seen_candidates
    )
    assert "Right explanation one\nRight explanation two" in [item["text"] for item in merged]


def test_llm_candidates_follow_visual_columns_when_layout_label_is_not_mergeable():
    boxes = [
        box("情绪疏导站", 520, 100, width=240, height=60, font_size=36, bold=True),
        box("——设立班级“悄悄话”", 520, 180, width=380, height=42),
        box("信箱,倾听孩子烦恼。", 521, 230, width=340, height=42),
    ]
    regions = [region("unknown", 480, 80, 460, 230)]
    seen_candidates = []

    def fake_llm_decider(candidates):
        seen_candidates.extend(candidates)
        candidate = candidates[0]
        by_text = {line["text"]: line["id"] for line in candidate["lines"]}
        return [
            {
                "candidate_id": candidate["candidate_id"],
                "line_ids": [
                    by_text["——设立班级“悄悄话”"],
                    by_text["信箱,倾听孩子烦恼。"],
                ],
            }
        ]

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=fake_llm_decider,
    )

    assert len(seen_candidates) == 1
    assert [line["text"] for line in seen_candidates[0]["lines"]] == [
        "情绪疏导站",
        "——设立班级“悄悄话”",
        "信箱,倾听孩子烦恼。",
    ]
    assert "——设立班级“悄悄话”\n信箱,倾听孩子烦恼。" in [item["text"] for item in merged]

def test_full_page_llm_mode_lets_model_group_without_candidates():
    boxes = [
        box("Left title", 100, 100, width=220, height=42, font_size=30, bold=True),
        box("Right title", 520, 100, width=240, height=42, font_size=30, bold=True),
        box("Left body one", 100, 158, width=300, height=34),
        box("Right body one", 520, 158, width=320, height=34),
        box("Left body two", 100, 198, width=300, height=34),
        box("Right body two", 520, 198, width=320, height=34),
    ]
    regions = [region("text", 80, 80, 820, 190)]
    seen_pages = []

    class FullPageDecider:
        request_count = 0
        total_seconds = 0.0

        def __call__(self, candidates):
            raise AssertionError("full-page mode should not build candidate requests")

        def decide_page_groups(self, page_payload):
            self.request_count += 1
            seen_pages.append(page_payload)
            by_text = {line["text"]: line["id"] for line in page_payload["lines"]}
            return [
                {
                    "ids": [
                        by_text["Right title"],
                        by_text["Right body one"],
                        by_text["Right body two"],
                    ],
                    "reason": "same right card",
                    "confidence": 0.93,
                }
            ]

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=FullPageDecider(),
        llm_merge_mode="full_page_llm",
    )

    assert len(seen_pages) == 1
    assert [line["text"] for line in seen_pages[0]["lines"]] == [
        "Left title",
        "Right title",
        "Left body one",
        "Right body one",
        "Left body two",
        "Right body two",
    ]
    assert "Right title\nRight body one\nRight body two" in [item["text"] for item in merged]
    assert any(item.get("merge_strategy") == "full_page_llm_ocr_textbox_merge" for item in merged)


def test_full_page_llm_mode_allows_wrapped_doc_title_group():
    boxes = [
        box("A Tale of Two Classes:", 100, 100, width=760, height=90, font_size=64),
        box("Adapting Supervised", 100, 205, width=720, height=92, font_size=62),
        box("Contrastive Learning", 100, 310, width=740, height=92, font_size=62),
        box("to Binary Imbalanced", 100, 415, width=720, height=92, font_size=62),
        box("Datasets", 100, 520, width=310, height=90, font_size=62),
        box("CVPR 2025", 100, 900, width=180, height=32, font_size=22),
    ]
    regions = [
        region("doc_title", 80, 80, 820, 560, order=1),
        region("footer", 80, 880, 260, 90, order=2),
    ]

    class FullPageDecider:
        def decide_page_groups(self, page_payload):
            by_text = {line["text"]: line["id"] for line in page_payload["lines"]}
            return [
                {
                    "ids": [
                        by_text["A Tale of Two Classes:"],
                        by_text["Adapting Supervised"],
                        by_text["Contrastive Learning"],
                        by_text["to Binary Imbalanced"],
                        by_text["Datasets"],
                    ],
                    "reason": "wrapped slide title",
                    "confidence": 0.94,
                }
            ]

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=FullPageDecider(),
        llm_merge_mode="full_page_llm",
    )

    assert [item["text"] for item in merged] == [
        "A Tale of Two Classes:\nAdapting Supervised\nContrastive Learning\nto Binary Imbalanced\nDatasets",
        "CVPR 2025",
    ]
    assert merged[0]["layout_label"] == "doc_title"
    assert merged[0]["merge_strategy"] == "full_page_llm_ocr_textbox_merge"


def test_full_page_vision_mode_uses_image_and_accepts_only_confident_typed_groups():
    boxes = [
        box("Wrapped line one", 100, 100, width=420, height=42),
        box("wrapped line two", 100, 150, width=390, height=42),
        box("Separate label", 100, 280, width=260, height=42),
    ]
    regions = [region("text", 80, 80, 520, 280)]
    seen = {}

    class VisionDecider:
        def decide_page_groups(self, page_payload):
            raise AssertionError("vision mode should use the image method")

        def decide_page_groups_with_image(self, page_payload, image_data_url):
            seen["page"] = page_payload
            seen["image"] = image_data_url
            by_text = {line["text"]: line["id"] for line in page_payload["lines"]}
            return [
                {
                    "ids": [by_text["Wrapped line one"], by_text["wrapped line two"]],
                    "merge_kind": "wrapped_paragraph",
                    "reason": "same visual container",
                    "confidence": 0.91,
                },
                {
                    "ids": [by_text["wrapped line two"], by_text["Separate label"]],
                    "merge_kind": "semantic_neighbors",
                    "reason": "unsupported type",
                    "confidence": 0.99,
                },
            ]

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=VisionDecider(),
        llm_merge_mode="full_page_vision_llm",
        page_image_data_url="data:image/jpeg;base64,ZmFrZQ==",
    )

    assert seen["image"] == "data:image/jpeg;base64,ZmFrZQ=="
    assert [item["text"] for item in merged] == [
        "Wrapped line one\nwrapped line two",
        "Separate label",
    ]
    assert merged[0]["merge_strategy"] == "full_page_vision_llm_ocr_textbox_merge"


def test_full_page_vision_mode_rejects_low_confidence_but_accepts_text_fallback():
    boxes = [
        box("Line one", 100, 100, width=320, height=42),
        box("Line two", 100, 150, width=320, height=42, font_size=30),
    ]
    regions = [region("text", 80, 80, 420, 180)]

    class VisionDecider:
        def decide_page_groups(self, page_payload):
            return []

        def decide_page_groups_with_image(self, page_payload, image_data_url):
            return [
                {
                    "ids": [line["id"] for line in page_payload["lines"]],
                    "merge_kind": "wrapped_paragraph",
                    "reason": "uncertain",
                    "confidence": 0.7,
                }
            ]

    rejected = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=VisionDecider(),
        llm_merge_mode="full_page_vision_llm",
        page_image_data_url="data:image/jpeg;base64,ZmFrZQ==",
    )
    assert [item["text"] for item in rejected] == ["Line one", "Line two"]

    class TextFallbackDecider:
        def decide_page_groups(self, page_payload):
            return [
                {
                    "ids": [line["id"] for line in page_payload["lines"]],
                    "reason": "wrapped",
                    "confidence": 0.9,
                }
            ]

    fallback = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=TextFallbackDecider(),
        llm_merge_mode="full_page_vision_llm",
        page_image_data_url=None,
    )
    assert [item["text"] for item in fallback] == ["Line one\nLine two"]
    assert fallback[0]["merge_strategy"] == "full_page_vision_llm_ocr_textbox_merge"


def test_merges_step_heading_with_following_explanatory_lines_despite_style_change():
    boxes = [
        box("Step 1: AI screening", 100, 100, width=260, height=62, font_size=42),
        box("Use AI to locate emotion category and crisis words,", 101, 170, width=520, height=42, font_size=26),
        box("then separate ordinary worries from crisis signals", 101, 218, width=500, height=40, font_size=25),
        box("Step 2: Human review", 100, 330, width=290, height=60, font_size=42),
        box("Combine daily behavior and context to correct", 101, 398, width=500, height=42, font_size=26),
        box("the AI judgment before taking action.", 101, 446, width=430, height=40, font_size=25),
    ]
    regions = [region("text", 80, 80, 620, 420)]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert [item["text"] for item in merged] == [
        "Step 1: AI screening\nUse AI to locate emotion category and crisis words,\nthen separate ordinary worries from crisis signals",
        "Step 2: Human review\nCombine daily behavior and context to correct\nthe AI judgment before taking action.",
    ]
    assert all(item.get("merge_strategy") == "step_heading_ocr_textbox_merge" for item in merged)


def test_inline_fragment_merge_preserves_rich_text_runs():
    boxes = [
        box("Green", 100, 100, width=70, height=30, font_size=23, font_color="#00aa66"),
        box("Black", 168, 99, width=70, height=32, font_size=23, font_color="#111111"),
    ]
    regions = [region("image", 80, 80, 260, 80)]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert len(merged) == 1
    assert merged[0]["text"] == "Green Black"
    assert merged[0]["rich_text_lines"] == [
        [
            {
                "text": "Green",
                "font_size": 23,
                "font_name": "Arial",
                "font_color": "#00aa66",
                "bold": False,
                "italic": False,
                "align": "left",
            },
            {
                "text": " Black",
                "font_size": 23,
                "font_name": "Arial",
                "font_color": "#111111",
                "bold": False,
                "italic": False,
                "align": "left",
            },
        ]
    ]


def test_inline_fragment_merge_allows_ocr_gap_and_overlap_noise():
    boxes = [
        box("机制:", 100, 100, width=86, height=44, font_size=28),
        box("学生初稿撰写", 234, 101, width=202, height=43, font_size=26),
        box("焦点:", 100, 220, width=108, height=46, font_size=32),
        box("锻炼学生甄别AI", 186, 221, width=245, height=44, font_size=27),
    ]
    regions = [
        region("text", 80, 80, 420, 100, order=1),
        region("text", 80, 200, 420, 100, order=2),
    ]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert [item["text"] for item in merged] == [
        "机制:学生初稿撰写",
        "焦点:锻炼学生甄别AI",
    ]
    assert all(item.get("merged_inline_count") == 2 for item in merged)


def test_full_page_payload_orders_same_visual_row_left_to_right_despite_y_noise():
    boxes = [
        box("《健康管理实务》课", 410, 100, width=300, height=44),
        box("课程标准与", 690, 100, width=190, height=44),
        box("严格对照现行", 100, 101, width=230, height=44),
        box("授课计划", 100, 168, width=180, height=44),
    ]
    regions = [region("text", 80, 80, 840, 180)]
    seen_pages = []

    class FullPageDecider:
        def decide_page_groups(self, page_payload):
            seen_pages.append(page_payload)
            return []

    merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=FullPageDecider(),
        llm_merge_mode="full_page_llm",
    )

    assert [line["text"] for line in seen_pages[0]["lines"]] == [
        "严格对照现行",
        "《健康管理实务》课课程标准与",
        "授课计划",
    ]


def test_full_page_llm_allows_same_visual_row_fragments_inside_body_group():
    boxes = [
        box("超越表层操作,提炼真实场景中", 100, 100, width=620, height=58, font_size=34),
        box("必需的“数据逻辑核查”", 100, 170, width=360, height=60, font_size=32),
        box("“复杂语境”", 720, 172, width=170, height=58, font_size=30),
        box("转化与数智工具能力。", 100, 240, width=520, height=58, font_size=31),
    ]
    regions = [region("text", 80, 80, 860, 260)]

    class FullPageDecider:
        def decide_page_groups(self, page_payload):
            return [
                {
                    "ids": [line["id"] for line in page_payload["lines"]],
                    "reason": "same wrapped paragraph with same-row phrase fragments",
                    "confidence": 0.91,
                }
            ]

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=FullPageDecider(),
        llm_merge_mode="full_page_llm",
    )

    assert len(merged) == 1
    assert merged[0]["text"] == (
        "超越表层操作,提炼真实场景中\n"
        "必需的“数据逻辑核查”\n"
        "“复杂语境”\n"
        "转化与数智工具能力。"
    )
    assert merged[0]["merge_strategy"] == "full_page_llm_ocr_textbox_merge"


def test_full_page_llm_rejects_same_row_independent_diagram_nodes():
    boxes = [
        box("健康信息采集与校对模块", 100, 100, width=390, height=54, font_size=30),
        box("健康宣教与沟通转化模块", 650, 101, width=390, height=54, font_size=30),
        box("慢病风险识别与评估支持模块", 1200, 100, width=430, height=54, font_size=30),
    ]
    regions = [region("image", 80, 80, 1600, 100)]

    class FullPageDecider:
        def decide_page_groups(self, page_payload):
            return [
                {
                    "ids": [line["id"] for line in page_payload["lines"]],
                    "reason": "same row diagram labels",
                    "confidence": 0.9,
                }
            ]

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=FullPageDecider(),
        llm_merge_mode="full_page_llm",
    )

    assert [item["text"] for item in merged] == [
        "健康信息采集与校对模块",
        "健康宣教与沟通转化模块",
        "慢病风险识别与评估支持模块",
    ]
    assert all(item.get("merge_strategy") != "full_page_llm_ocr_textbox_merge" for item in merged)


def test_llm_can_merge_callout_lines_inside_image_layout_region():
    boxes = [
        box("Term ambiguity", 1028, 540, width=198, height=56),
        box("As index grows, Fluid means liquid in", 1030, 612, width=631, height=40),
        box("general text, but liquid/gas in physics.", 1028, 656, width=616, height=42),
        box("Accuracy", 193, 755, width=66, height=281),
    ]
    regions = [region("image", 173, 464, 2161, 886)]
    seen_candidates = []

    def fake_llm_decider(candidates):
        seen_candidates.extend(candidates)
        candidate = next(
            item for item in candidates if item["lines"][0]["text"] == "Term ambiguity"
        )
        return [
            {
                "candidate_id": candidate["candidate_id"],
                "line_ids": [line["id"] for line in candidate["lines"]],
            }
        ]

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=fake_llm_decider,
    )

    assert seen_candidates
    assert [item["text"] for item in merged] == [
        "Term ambiguity\nAs index grows, Fluid means liquid in\ngeneral text, but liquid/gas in physics.",
        "Accuracy",
    ]
    assert merged[0]["merge_strategy"] == "llm_assisted_ocr_textbox_merge"
    assert merged[0]["layout_label"] == "image"


def test_llm_can_merge_image_callout_lines_when_noise_breaks_reading_order():
    boxes = [
        box("输入:100,000+", 996, 976, width=409, height=80),
        box("算法成果转化", 1680, 1004, width=449, height=94),
        box("Nosoadt", 573, 1025, width=77, height=27),
        box("真实数据", 1159, 1056, width=233, height=78),
        box("输出:预测转录因子", 999, 1215, width=500, height=72),
        box("Pealtional", 883, 1274, width=108, height=31),
        box("-DNA结合", 1143, 1290, width=272, height=80),
        box("Encoding", 882, 1302, width=106, height=36),
        box("信号", 1142, 1369, width=130, height=81),
    ]
    regions = [region("image", 354, 346, 3123, 1334)]
    seen_candidates = []

    def fake_llm_decider(candidates):
        seen_candidates.extend(candidates)
        groups = []
        for candidate in candidates:
            by_text = {line["text"]: line["id"] for line in candidate["lines"]}
            if "输入:100,000+" in by_text and "真实数据" in by_text:
                groups.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "line_ids": [by_text["输入:100,000+"], by_text["真实数据"]],
                    }
                )
            if (
                "输出:预测转录因子" in by_text
                and "-DNA结合" in by_text
                and "信号" in by_text
            ):
                groups.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "line_ids": [
                            by_text["输出:预测转录因子"],
                            by_text["-DNA结合"],
                            by_text["信号"],
                        ],
                    }
                )
        return groups

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=fake_llm_decider,
    )

    assert any(
        [line["text"] for line in candidate["lines"]] == ["输入:100,000+", "真实数据"]
        for candidate in seen_candidates
    )
    assert any(
        [line["text"] for line in candidate["lines"]]
        == ["输出:预测转录因子", "-DNA结合", "信号"]
        for candidate in seen_candidates
    )
    assert "输入:100,000+\n真实数据" in [item["text"] for item in merged]
    assert "输出:预测转录因子\n-DNA结合\n信号" in [item["text"] for item in merged]


def test_llm_candidates_include_v2_layout_context_and_prefer_tighter_text_region():
    boxes = [
        box("Input:100,000+", 996, 976, width=409, height=80),
        box("real data", 1159, 1056, width=233, height=78),
    ]
    regions = [
        region("image", 354, 346, 3123, 1334, order=1_000_002),
        region("text", 994, 975, 416, 167, order=4),
    ]
    seen_candidates = []

    def fake_llm_decider(candidates):
        seen_candidates.extend(candidates)
        candidate = candidates[0]
        return [
            {
                "candidate_id": candidate["candidate_id"],
                "line_ids": [line["id"] for line in candidate["lines"]],
            }
        ]

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=fake_llm_decider,
    )

    assert len(seen_candidates) == 1
    assert seen_candidates[0]["layout_label"] == "text"
    assert seen_candidates[0]["layout_order"] == 4
    assert seen_candidates[0]["layout_box"] == {
        "x": 994,
        "y": 975,
        "width": 416,
        "height": 167,
    }
    assert merged[0]["text"] == "Input:100,000+\nreal data"
    assert merged[0]["merge_strategy"] == "llm_assisted_ocr_textbox_merge"


def test_llm_can_merge_table_cell_lines_by_column_without_cross_column_merge():
    boxes = [
        box("Block old chunks", 532, 576, width=317, height=43),
        box("Ensures current", 942, 577, width=298, height=42),
        box("via WHERE clauses", 527, 626, width=365, height=45),
        box("results, but index size", 941, 627, width=401, height=46),
        box("during query.", 528, 678, width=250, height=54),
        box("remains bloated.", 942, 680, width=310, height=41),
    ]
    regions = [region("table", 116, 426, 2182, 942)]

    def fake_llm_decider(candidates):
        groups = []
        for candidate in candidates:
            by_text = {line["text"]: line["id"] for line in candidate["lines"]}
            if "Block old chunks" in by_text:
                groups.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "line_ids": [
                            by_text["Block old chunks"],
                            by_text["via WHERE clauses"],
                            by_text["during query."],
                        ],
                    }
                )
            if "Ensures current" in by_text:
                groups.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "line_ids": [
                            by_text["Ensures current"],
                            by_text["results, but index size"],
                            by_text["remains bloated."],
                        ],
                    }
                )
        return groups

    merged = merge_ocr_textboxes_with_layout(
        boxes,
        regions,
        enabled=True,
        llm_merge_decider=fake_llm_decider,
    )

    assert [item["text"] for item in merged] == [
        "Block old chunks\nvia WHERE clauses\nduring query.",
        "Ensures current\nresults, but index size\nremains bloated.",
    ]
    assert all(item["layout_label"] == "table" for item in merged)
    assert all(item["merge_strategy"] == "llm_assisted_ocr_textbox_merge" for item in merged)


def test_does_not_inline_merge_table_columns_that_are_near_each_other():
    boxes = [
        box("chunks post-retrieval.", 532, 1254, width=369, height=54),
        box("adds processing latency.", 941, 1254, width=461, height=54),
    ]
    regions = [region("table", 116, 426, 2182, 942)]

    merged = merge_ocr_textboxes_with_layout(boxes, regions, enabled=True)

    assert [item["text"] for item in merged] == [
        "chunks post-retrieval.",
        "adds processing latency.",
    ]


def test_returns_original_when_disabled_or_no_regions():
    boxes = [box("One", 100, 100), box("Two", 100, 130)]

    assert merge_ocr_textboxes_with_layout(boxes, [], enabled=False) == boxes
    assert merge_ocr_textboxes_with_layout(boxes, [], enabled=True) == boxes
