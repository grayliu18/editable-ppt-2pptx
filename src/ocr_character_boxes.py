"""Keep Paddle's CTC character positions instead of grouping Latin words/symbols.

The adapter belongs to one OCR instance. It does not patch Paddle classes or
module globals, and does not run an additional recognition model.
"""

import logging


logger = logging.getLogger(__name__)


class CharacterBoxDecoder:
    def __init__(self, decoder):
        self.decoder = decoder

    def __call__(self, *args, **kwargs):
        texts, scores = self.decoder(*args, **kwargs)
        if not kwargs.get("return_word_box"):
            return texts, scores

        character_texts = []
        for text, word_info in texts:
            column_count, words, word_columns, _states = word_info
            characters = [char for word in words for char in word]
            columns = [column for group in word_columns for column in group]
            if "".join(characters) != text or len(characters) != len(columns):
                raise ValueError("Paddle CTC character alignment does not match recognized text")
            # Paddle's non-CJK box calculation exposes the original CTC peak.
            # Keep every character separate, including '%' followed by a comma.
            character_texts.append((text, [
                column_count,
                [[char] for char in characters],
                [[column] for column in columns],
                ["en&num"] * len(characters),
            ]))
        return character_texts, scores


def enable_character_boxes(ocr):
    pipeline = ocr.paddlex_pipeline
    pipelines = pipeline._pipelines if getattr(pipeline, "multi_device_inference", False) else [pipeline]
    for item in pipelines:
        recognizer = item.text_rec_model
        if not callable(getattr(recognizer, "post_op", None)):
            raise RuntimeError("Character colors require PaddleX CTC text recognition (validated with PaddleOCR 3.4)")
        if not isinstance(recognizer.post_op, CharacterBoxDecoder):
            recognizer.post_op = CharacterBoxDecoder(recognizer.post_op)
    logger.info("PaddleOCR character boxes enabled for per-character text colors")
