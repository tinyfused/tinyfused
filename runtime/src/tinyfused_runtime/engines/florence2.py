# SPDX-License-Identifier: MIT
"""Shared Florence-2 tokenizer, post-processing, ABI bindings, and inference helpers."""

from __future__ import annotations

import ctypes
import glob
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _florence2
from tinyfused_runtime._env import resolve_weight_quant

from ._ctypes_wrapper import bind_signatures, decode_last_error, native_call

# Transformers' early_stopping as the native decoder numbers it.
EARLY_STOPPING: Dict[Any, int] = {False: 0, True: 1, "never": 2}

# quant= mode -> decoder weights the packed .tfw holds. auto (the default) is lossless: fp16.
FLORENCE2_QUANT = {"auto": "fp16", "fp16": "fp16", "q8": "q8"}
NATIVE_TOKENS = 1022  # new tokens that fit in the decoder's 1024 places

EXTRA_SPECIAL_TOKENS: List[str] = (
    ["<od>", "</od>", "<ocr>", "</ocr>"]
    + [f"<loc_{x}>" for x in range(1000)]
    + [
        "<cap>",
        "</cap>",
        "<ncap>",
        "</ncap>",
        "<dcap>",
        "</dcap>",
        "<grounding>",
        "</grounding>",
        "<seg>",
        "</seg>",
        "<sep>",
        "<region_cap>",
        "</region_cap>",
        "<region_to_desciption>",
        "</region_to_desciption>",
        "<proposal>",
        "</proposal>",
        "<poly>",
        "</poly>",
        "<and>",
    ]
)

TASK_PROMPTS_WITHOUT_INPUTS: Dict[str, str] = {
    "<OCR>": "What is the text in the image?",
    "<OCR_WITH_REGION>": "What is the text in the image, with regions?",
    "<CAPTION>": "What does the image describe?",
    "<DETAILED_CAPTION>": "Describe in detail what is shown in the image.",
    "<MORE_DETAILED_CAPTION>": "Describe with a paragraph what is shown in the image.",
    "<OD>": "Locate the objects with category name in the image.",
    "<DENSE_REGION_CAPTION>": "Locate the objects in the image, with their descriptions.",
    "<REGION_PROPOSAL>": "Locate the region proposals in the image.",
}

TASK_PROMPTS_WITH_INPUT: Dict[str, str] = {
    "<CAPTION_TO_PHRASE_GROUNDING>": "Locate the phrases in the caption: {input}",
    **_florence2.POLYGON_PROMPTS,
    "<OPEN_VOCABULARY_DETECTION>": "Locate {input} in the image.",
    "<REGION_TO_CATEGORY>": "What is the region {input}?",
    "<REGION_TO_DESCRIPTION>": "What does the region {input} describe?",
    "<REGION_TO_OCR>": "What text is in the region {input}?",
}

TASKS_POST_PROCESS_TYPE: Dict[str, str] = {
    "<OCR>": "pure_text",
    "<OCR_WITH_REGION>": "ocr",
    "<CAPTION>": "pure_text",
    "<DETAILED_CAPTION>": "pure_text",
    "<MORE_DETAILED_CAPTION>": "pure_text",
    "<OD>": "description_with_bboxes",
    "<DENSE_REGION_CAPTION>": "description_with_bboxes",
    "<CAPTION_TO_PHRASE_GROUNDING>": "phrase_grounding",
    "<REFERRING_EXPRESSION_SEGMENTATION>": "polygons",
    "<REGION_TO_SEGMENTATION>": "polygons",
    "<OPEN_VOCABULARY_DETECTION>": "description_with_bboxes_or_polygons",
    "<REGION_TO_CATEGORY>": "pure_text",
    "<REGION_TO_DESCRIPTION>": "pure_text",
    "<REGION_TO_OCR>": "pure_text",
    "<REGION_PROPOSAL>": "bboxes",
}

PHRASE_GROUNDING_BLACKLIST = frozenset(
    [
        "it",
        "I",
        "me",
        "mine",
        "you",
        "your",
        "yours",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "they",
        "them",
        "their",
        "theirs",
        "one",
        "oneself",
        "we",
        "us",
        "our",
        "ours",
        "myself",
        "yourself",
        "himself",
        "herself",
        "itself",
        "ourselves",
        "yourselves",
        "themselves",
        "this",
        "that",
        "these",
        "those",
        "who",
        "whom",
        "whose",
        "which",
        "what",
        "all",
        "another",
        "any",
        "anybody",
        "anyone",
        "anything",
        "each",
        "everybody",
        "everyone",
        "everything",
        "few",
        "many",
        "nobody",
        "none",
        "several",
        "some",
        "somebody",
        "someone",
        "something",
        "each other",
        "one another",
        "the image",
        "image",
        "images",
        "the",
        "a",
        "an",
        "a group",
        "other objects",
        "lots",
        "a set",
    ]
)

_VP, _CP, _CI = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
_F32P, _F64P = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)

_COMMON_SIGNATURES = {
    "destroy": ([_VP], None),
    "reached_limit": ([_VP], _CI),
    "last_error": ([], _CP),
    "get_config": ([_VP, _VP, _CI], _CI),
    "preprocess_rgb": ([_VP, _VP, _CI, _CI, _VP, _F64P], _CI),
    "encode_image": ([_VP, _VP, _CI, _CI, _VP, _CI, _VP, _F64P], _CI),
    "encode_prompt": ([_VP, _VP, _CI, _CI, _CI, _VP, _F64P], _CI),
    "decode": (
        [
            _VP, _VP, _CI, _CI, ctypes.c_float, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI,
            _VP, _CI, _F32P, _VP, _F64P, _CI, _CI,
        ],
        _CI,
    ),
}


def validate_search(ngram: int, penalty: float) -> None:
    """Check direct callers before the C ABI narrows the decoding parameters."""
    if type(ngram) is not int or ngram == 1 or not 0 <= ngram < 2**31:
        raise ValueError(
            "unsupported Florence-2 decoding strategy for no_repeat_ngram_size"
        )
    limit = float(np.finfo(np.float32).max)
    if type(penalty) not in (int, float) or not -limit <= penalty <= limit:
        raise ValueError("unsupported Florence-2 decoding strategy for length_penalty")


def check_request(
    limit: int, beams: int, ngram: int, penalty: float, early_stopping: bool | str
) -> None:
    validate_search(ngram, penalty)
    if limit < 2 or not 1 <= beams <= 8:
        raise ValueError("Florence-2 generation exceeds the native token or beam limit")
    if early_stopping not in EARLY_STOPPING:
        raise ValueError("early_stopping must be False, True or 'never'")
    if early_stopping == "never" and limit > NATIVE_TOKENS:
        # The rule depends on the full limit, which the decoder does not reach.
        raise ValueError("early_stopping='never' needs a native token limit")


def _dequantize_boxes(
    boxes: List[List[int]],
    image_size: Tuple[int, int],
    bins: Tuple[int, int] = (1000, 1000),
) -> List[List[float]]:
    size_w, size_h = image_size
    bw, bh = bins
    sw = size_w / float(bw)
    sh = size_h / float(bh)
    return [
        [(b[0] + 0.5) * sw, (b[1] + 0.5) * sh, (b[2] + 0.5) * sw, (b[3] + 0.5) * sh]
        for b in boxes
    ]


def _dequantize_coords(
    coords: List[int], image_size: Tuple[int, int], bins: Tuple[int, int] = (1000, 1000)
) -> List[float]:
    size_w, size_h = image_size
    bw, bh = bins
    sw = size_w / float(bw)
    sh = size_h / float(bh)
    out: List[float] = []
    for i in range(0, len(coords) - 1, 2):
        out.append((coords[i] + 0.5) * sw)
        out.append((coords[i + 1] + 0.5) * sh)
    return out


def _pp_ocr(text: str, image_size: Tuple[int, int]) -> Dict[str, Any]:
    t = text.replace("<s>", "")
    pat = r"(.+?)<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>"
    quad_boxes, labels = [], []
    for m in re.findall(pat, t):
        quad_boxes.append(_dequantize_coords([int(x) for x in m[1:]], image_size))
        labels.append(str(m[0]))
    return {"quad_boxes": quad_boxes, "labels": labels}


def _parse_box_phrase(
    phrase_text: str,
    image_size: Tuple[int, int],
    *,
    allow_empty: bool,
    blacklist: frozenset[str],
) -> tuple[list[list[float]], list[str]]:
    s = phrase_text.replace("<ground>", "", 1).replace("<obj>", "", 1)
    if s == "" and not allow_empty:
        return [], []
    m_ph = re.search(r"^\s*(.*?)(?=<od>|</od>|<box>|</box>|<bbox>|</bbox>|<loc_)", s)
    if m_ph is None:
        return [], []
    raw_phrase = m_ph.group().strip()
    if blacklist and raw_phrase in blacklist:
        return [], []
    box_matches = list(
        re.finditer(r"<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>", phrase_text)
    )
    if not box_matches:
        return [], []
    phrase = raw_phrase.encode("ascii", errors="ignore").decode("ascii")
    bins = [[int(bm.group(j)) for j in range(1, 5)] for bm in box_matches]
    boxes = _dequantize_boxes(bins, image_size)
    return boxes, [str(phrase)] * len(boxes)


def _pp_boxes(
    text: str,
    image_size: Tuple[int, int],
    *,
    allow_empty: bool,
    blacklist: frozenset[str] = frozenset(),
) -> Dict[str, Any]:
    t = text.replace("<s>", "").replace("</s>", "").replace("<pad>", "")
    pat = r"(?:(?:<loc_\d+>){4,})" if allow_empty else r"([^<]+(?:<loc_\d+>){4,})"
    bboxes_out: list[list[float]] = []
    labels_out: list[str] = []
    for phrase_text in re.findall(pat, t):
        boxes, labels = _parse_box_phrase(
            phrase_text, image_size, allow_empty=allow_empty, blacklist=blacklist
        )
        bboxes_out.extend(boxes)
        labels_out.extend(labels)
    return {"bboxes": bboxes_out, "labels": labels_out}


def _extract_instance_polygons(
    sub: str, image_size: Tuple[int, int]
) -> List[List[float]]:
    poly_pat = r"((?:<loc_\d+>)+)(?:<sep>|$)"
    polys: List[List[float]] = []
    for pm in re.finditer(poly_pat, sub):
        pts = [int(m.group(1)) for m in re.finditer(r"<loc_(\d+)>", pm.group(1))]
        if len(pts) % 2 == 1:
            pts = pts[:-1]
        polys.append(_dequantize_coords(pts, image_size))
    return polys


def _parse_polygon_phrase(
    phrase_text: str, image_size: Tuple[int, int], *, allow_empty: bool
) -> tuple[list[List[List[float]]], list[str]]:
    s = re.sub(r"^loc_\d+>", "", phrase_text, count=1)
    if s == "" and not allow_empty:
        return [], []
    m_ph = re.search(
        r"^\s*(.*?)(?=<od>|</od>|<box>|</box>|<bbox>|</bbox>|<loc_|<poly>)", s
    )
    if m_ph is None:
        return [], []
    phrase = m_ph.group().strip()
    insts = (
        [m.group(1) for m in re.finditer(r"<poly>(.*?)</poly>", phrase_text)]
        if ("<poly>" in phrase_text and "</poly>" in phrase_text)
        else [phrase_text]
    )
    polys_out = [p for sub in insts if (p := _extract_instance_polygons(sub, image_size))]
    return polys_out, [str(phrase)] * len(polys_out)


def _pp_polygons(
    text: str, image_size: Tuple[int, int], *, ptype: str
) -> Dict[str, Any]:
    if ptype == "description_with_bboxes_or_polygons" and "<poly>" not in text:
        res = _pp_boxes(text, image_size, allow_empty=False)
        return {
            "bboxes": res["bboxes"],
            "bboxes_labels": res["labels"],
            "polygons": [],
            "polygons_labels": [],
        }
    allow_empty = ptype == "polygons"
    t = text.replace("<s>", "").replace("</s>", "").replace("<pad>", "")
    toks = r"<loc_\d+>|<sep>|<poly>|</poly>"
    pat = rf"(?:(?:{toks}){{4,}})" if allow_empty else rf"([^<]+(?:{toks}){{4,}})"
    polygons_out: list[List[List[float]]] = []
    labels_out: list[str] = []
    for phrase_text in re.findall(pat, t):
        polys, labels = _parse_polygon_phrase(
            phrase_text, image_size, allow_empty=allow_empty
        )
        polygons_out.extend(polys)
        labels_out.extend(labels)
    if ptype == "description_with_bboxes_or_polygons":
        return {
            "bboxes": [],
            "bboxes_labels": [],
            "polygons": polygons_out,
            "polygons_labels": labels_out,
        }
    return {"polygons": polygons_out, "labels": labels_out}


def post_process_generation(
    text: str, task: str, image_size: Tuple[int, int]
) -> Dict[str, Any]:
    """Exact pure-Python equivalent of HF `Florence2Processor.post_process_generation`."""
    ptype = TASKS_POST_PROCESS_TYPE.get(task, "pure_text")
    if ptype == "pure_text":
        return {task: text.replace("<s>", "").replace("</s>", "")}
    if ptype == "ocr":
        return {task: _pp_ocr(text, image_size)}
    if ptype in ("description_with_bboxes", "bboxes"):
        return {task: _pp_boxes(text, image_size, allow_empty=(ptype == "bboxes"))}
    if ptype == "phrase_grounding":
        return {
            task: _pp_boxes(
                text,
                image_size,
                allow_empty=False,
                blacklist=PHRASE_GROUNDING_BLACKLIST,
            )
        }
    if ptype in ("polygons", "description_with_bboxes_or_polygons"):
        return {task: _pp_polygons(text, image_size, ptype=ptype)}
    raise ValueError(f"Unsupported Florence-2 post-process type: {ptype}")


class Florence2Tokenizer:
    """Zero-PyTorch / Zero-Transformers Florence-2 BPE tokenizer (51,289 tokens)."""

    def __init__(self, tokenizer_json_path: Union[str, Path]):
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        self.tok = Tokenizer.from_file(str(tokenizer_json_path))
        self.tok.add_special_tokens(EXTRA_SPECIAL_TOKENS)
        vocab = self.tok.get_vocab_size()
        # Transformers-converted checkpoints append the <image> placeholder to the 51,289 text tokens.
        if vocab != 51289 and not (
            vocab == 51290 and self.tok.token_to_id("<image>") == 51289
        ):
            raise ValueError(f"Expected 51289 vocab, got {vocab}")
        self.bos_token_id = 0
        self.pad_token_id = 1
        self.eos_token_id = 2

    def construct_prompt(
        self, task_prompt: str, text_input: Optional[str] = None
    ) -> str:
        full_text = task_prompt if text_input is None else (task_prompt + text_input)
        for tok_str, tmpl in TASK_PROMPTS_WITHOUT_INPUTS.items():
            if tok_str in full_text:
                if full_text != tok_str:
                    raise ValueError(f"Task token {tok_str} takes no extra text input.")
                return tmpl
        for tok_str, tmpl in TASK_PROMPTS_WITH_INPUT.items():
            if tok_str in full_text:
                return tmpl.format(input=full_text.replace(tok_str, ""))
        return full_text

    def encode_prompt(
        self, task_prompt: str, text_input: Optional[str] = None
    ) -> np.ndarray:
        prompt = self.construct_prompt(task_prompt, text_input)
        return np.asarray(self.tok.encode(prompt).ids, dtype=np.int32)

    def decode(
        self, token_ids: Union[List[int], np.ndarray], skip_special_tokens: bool = False
    ) -> str:
        ids = (
            token_ids.tolist() if isinstance(token_ids, np.ndarray) else list(token_ids)
        )
        return str(self.tok.decode(ids, skip_special_tokens=skip_special_tokens))


def find_default_tokenizer_json() -> Path:
    candidates = glob.glob(
        os.path.expanduser(
            "~/.cache/huggingface/hub/models--microsoft--Florence-2-base-ft/snapshots/*/tokenizer.json"
        )
    )
    if candidates:
        return Path(sorted(candidates)[-1])
    raise FileNotFoundError(
        "Could not find cached Florence-2 tokenizer.json; pass tokenizer_json explicitly."
    )


def bind_florence2_abi(engine: Any, *, create_arity: int, bind_cuda_extras: bool) -> None:
    """Bind ``tf_fl_*`` ctypes signatures onto ``engine._lib``."""
    lib = engine._lib
    bind_signatures(
        lib,
        "tf_fl",
        {**_COMMON_SIGNATURES, "create": ([_CP] * create_arity, _VP)},
    )
    if not bind_cuda_extras:
        return
    on_card = getattr(lib, "tf_fl_encode_image_device", None)
    if on_card is not None:
        on_card.argtypes = [_VP, ctypes.c_size_t, ctypes.c_size_t, _CI, ctypes.c_size_t, _CI, _F64P]
        on_card.restype = _CI
        engine.reads_device_pixels = True
    together = getattr(lib, "tf_fl_rows_decode", None)
    if together is not None:
        together.argtypes = [
            _VP, _CI, _CI, _CI, ctypes.c_float, _CI, _CI, _CI, _CI, _CI,
            _VP, _CI, _VP, _F64P, _CI, _CI,
        ]
        together.restype = _CI
        lib.tf_fl_rows_reserve.argtypes = [_VP, _CI, _CI]
        lib.tf_fl_rows_reserve.restype = _CI
        lib.tf_fl_rows_put.argtypes = [_VP, _CI]
        lib.tf_fl_rows_put.restype = _CI
        engine._decodes_together = True


def finish_florence2_init(engine: Any) -> None:
    if not engine._h:
        err = decode_last_error(engine._lib, "tf_fl_last_error", "unknown")
        raise RuntimeError(f"tf_fl_create failed: {err}")
    engine._cached_img_key = None
    engine._cached_img_size = None
    engine._dec_prompt = np.array([2, 0], dtype=np.int32)
    engine._out_buf = np.zeros(1024, dtype=np.int32)


def load_rgb(image: Any) -> Tuple[np.ndarray, Tuple[int, int]]:
    if isinstance(image, (str, Path)):
        from PIL import Image  # type: ignore[import-not-found]

        im = Image.open(image).convert("RGB")
        rgb = np.ascontiguousarray(np.array(im, dtype=np.uint8))
        return rgb, (im.width, im.height)
    if not isinstance(image, np.ndarray) and hasattr(image, "convert"):
        im = image.convert("RGB") if getattr(image, "mode", None) != "RGB" else image
        rgb = np.ascontiguousarray(np.array(im, dtype=np.uint8))
        return rgb, (im.width, im.height)
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if not (arr.ndim == 3 and arr.shape[2] == 3):
        raise ValueError(f"Expected [H, W, 3] RGB uint8, got {arr.shape}")
    return arr, (int(arr.shape[1]), int(arr.shape[0]))


def encode_image_core(
    engine: Any,
    image: Any,
    mode: int,
    *,
    return_features: bool = False,
    force: bool = False,
) -> Tuple[Optional[np.ndarray], float]:
    rgb, img_size = engine._load_rgb(image)
    fp = engine._fingerprint(rgb)
    if not force and not return_features and fp == engine._cached_img_key:
        return None, 0.0
    feats = np.empty((577, 768), dtype=np.float32) if return_features else None
    ms = ctypes.c_double(0.0)
    engine._cached_img_key = engine._cached_img_size = None  # a call that fails leaves no image behind
    rc = engine._lib.tf_fl_encode_image(
        engine._h,
        rgb.ctypes.data,
        rgb.shape[0],
        rgb.shape[1],
        None,
        mode,
        feats.ctypes.data if feats is not None else None,
        ctypes.byref(ms),
    )
    if rc < 0:
        raise RuntimeError(
            f"tf_fl_encode_image failed: {engine._lib.tf_fl_last_error().decode()}"
        )
    engine._cached_img_key = fp
    engine._cached_img_size = img_size
    return feats, float(ms.value)


def decode_ids_core(
    engine: Any,
    *,
    max_new_tokens: int,
    num_beams: int,
    no_repeat_ngram_size: int,
    length_penalty: float,
    forced_bos: int | None,
    forced_eos: bool,
    early_stopping: bool | str,
    steps: int,
) -> np.ndarray | None:
    prefix_length = 1 if forced_bos is None else 2
    beyond = max_new_tokens > NATIVE_TOKENS
    q8 = int(engine.quant == "q8")  # decoder, logits head and cross-attention K/V
    length = engine._lib.tf_fl_decode(
        engine._h,
        engine._dec_prompt.ctypes.data,
        prefix_length,
        num_beams,
        length_penalty,
        min(max_new_tokens, NATIVE_TOKENS) + 1 - prefix_length,
        2,
        no_repeat_ngram_size,
        -1 if forced_bos is None else forced_bos,
        q8,
        q8,
        q8,
        steps,
        engine._out_buf.ctypes.data,
        engine._out_buf.size,
        None,
        None,
        None,
        int(forced_eos and not beyond),
        EARLY_STOPPING[early_stopping],
    )
    if length < 0:
        raise RuntimeError(engine._lib.tf_fl_last_error().decode())
    if beyond and engine._lib.tf_fl_reached_limit(engine._h):
        return None
    return engine._out_buf[:length].copy()


def _resolve_task_modes(
    engine: Any,
    quant: Optional[str],
    xkv_q8: Optional[bool],
    default_xkv_from_q8: bool,
) -> tuple[int, int]:
    use_quant = (
        engine.quant
        if quant is None
        else resolve_weight_quant("florence2", quant, FLORENCE2_QUANT)
    )
    qm = int(use_quant == "q8")
    use_xkv = (qm == 1 and default_xkv_from_q8) if xkv_q8 is None else bool(xkv_q8)
    return qm, int(use_xkv)


def _format_task_result(
    engine: Any,
    task_prompt: str,
    n_toks: int,
    ms_vis: float,
    ms_enc: float,
    ms_dec: float,
    return_timings: bool,
    missing_size_msg: str,
) -> Any:
    token_ids = engine._out_buf[:n_toks].copy()
    raw_text = engine.tokenizer.decode(token_ids, skip_special_tokens=False)
    if engine._cached_img_size is None:
        raise RuntimeError(missing_size_msg)
    parsed = post_process_generation(
        raw_text, task=task_prompt, image_size=engine._cached_img_size
    )
    if not return_timings:
        return parsed
    return parsed, {
        "vision_ms": ms_vis,
        "encoder_ms": ms_enc,
        "decoder_ms": ms_dec,
        "total_ms": ms_vis + ms_enc + ms_dec,
        "n_tokens": int(n_toks),
        "new_tokens": max(0, int(n_toks) - 2),
        "raw_text": raw_text,
        "token_ids": token_ids.tolist(),
    }


def run_task_core(
    engine: Any,
    task_prompt: str,
    *,
    image: Any,
    text_input: Optional[str],
    num_beams: int,
    max_new_tokens: int,
    no_repeat_ngram_size: int,
    length_penalty: float,
    quant: Optional[str],
    xkv_q8: Optional[bool],
    default_xkv_from_q8: bool,
    encode_mode: int,
    steps: int,
    use_cache: bool,
    return_timings: bool,
    missing_size_msg: str,
) -> Any:
    validate_search(no_repeat_ngram_size, length_penalty)
    qm, xkv_flag = _resolve_task_modes(engine, quant, xkv_q8, default_xkv_from_q8)
    ms_vis = 0.0
    if image is not None:
        _, ms_vis = encode_image_core(engine, image, encode_mode, force=(not use_cache))
    elif engine._cached_img_size is None:
        raise ValueError("Must pass `image` or call `encode_image(image)` first.")

    prompt_ids = engine.tokenizer.encode_prompt(task_prompt, text_input)
    ms_enc, ms_dec, score = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_float(0.0)
    if engine._lib.tf_fl_encode_prompt(
        engine._h, prompt_ids.ctypes.data, int(prompt_ids.size),
        encode_mode, xkv_flag, None, ctypes.byref(ms_enc),
    ) < 0:
        raise RuntimeError(
            f"tf_fl_encode_prompt failed: {engine._lib.tf_fl_last_error().decode()}"
        )
    n_toks = engine._lib.tf_fl_decode(
        engine._h, engine._dec_prompt.ctypes.data, 2, int(num_beams),
        float(length_penalty), int(max_new_tokens), 2, int(no_repeat_ngram_size),
        0, qm, qm, xkv_flag, steps, engine._out_buf.ctypes.data, 1024,
        ctypes.byref(score), None, ctypes.byref(ms_dec), 0, EARLY_STOPPING[True],
    )
    if n_toks < 0:
        raise RuntimeError(
            f"tf_fl_decode failed: {engine._lib.tf_fl_last_error().decode()}"
        )
    return _format_task_result(
        engine, task_prompt, n_toks, ms_vis, float(ms_enc.value), float(ms_dec.value),
        return_timings, missing_size_msg,
    )


@native_call
def florence2_encode_image_cuda(
    self: Any,
    image: Any,
    use_cuda_graph: Optional[bool] = None,
    return_features: bool = False,
    force: bool = False,
) -> Tuple[Optional[np.ndarray], float]:
    cg = self.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)
    return encode_image_core(
        self, image, 1 if cg else 0, return_features=return_features, force=force
    )


@native_call
def florence2_encode_image_metal(
    self: Any,
    image: Any,
    lpc: Optional[int] = None,
    return_features: bool = False,
    force: bool = False,
) -> Tuple[Optional[np.ndarray], float]:
    """Run GPU bicubic resize + DaViT + projection and cache 577 image tokens on GPU."""
    use_lpc = self._profile_params()[0] if lpc is None else lpc
    return encode_image_core(
        self, image, use_lpc, return_features=return_features, force=force
    )


@native_call
def florence2_run_task_cuda(
    self: Any,
    task_prompt: str,
    image: Optional[Any] = None,
    text_input: Optional[str] = None,
    num_beams: int = 3,
    max_new_tokens: int = 256,
    no_repeat_ngram_size: int = 3,
    length_penalty: float = 1.0,
    quant: Optional[str] = None,
    xkv_q8: Optional[bool] = None,
    use_cache: bool = True,
    use_cuda_graph: Optional[bool] = None,
    return_timings: bool = False,
) -> Any:
    validate_search(no_repeat_ngram_size, length_penalty)
    cg = self.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)
    return run_task_core(
        self,
        task_prompt,
        image=image,
        text_input=text_input,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        no_repeat_ngram_size=no_repeat_ngram_size,
        length_penalty=length_penalty,
        quant=quant,
        xkv_q8=xkv_q8,
        default_xkv_from_q8=False,
        encode_mode=1 if cg else 0,
        steps=self.steps_per_batch,
        use_cache=use_cache,
        return_timings=return_timings,
        missing_size_msg="check failed: self._cached_img_size is not None",
    )


@native_call
def florence2_run_task_metal(
    self: Any,
    task_prompt: str,
    image: Optional[Any] = None,
    text_input: Optional[str] = None,
    num_beams: int = 3,
    max_new_tokens: int = 256,
    no_repeat_ngram_size: int = 3,
    length_penalty: float = 1.0,
    quant: Optional[str] = None,
    xkv_q8: Optional[bool] = None,
    profile: Optional[str] = None,
    use_cache: bool = True,
    return_timings: bool = False,
) -> Any:
    """Run any Florence-2 task end-to-end with zero PyTorch / transformers!"""
    validate_search(no_repeat_ngram_size, length_penalty)
    lpc, spb = self._profile_params(profile)
    return run_task_core(
        self,
        task_prompt,
        image=image,
        text_input=text_input,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        no_repeat_ngram_size=no_repeat_ngram_size,
        length_penalty=length_penalty,
        quant=quant,
        xkv_q8=xkv_q8,
        default_xkv_from_q8=True,
        encode_mode=lpc,
        steps=spb,
        use_cache=use_cache,
        return_timings=return_timings,
        missing_size_msg="Image must be encoded before post-processing",
    )


FLORENCE2_COMMON_METHODS = {
    "_load_rgb": staticmethod(load_rgb),
    "_fingerprint": staticmethod(_florence2.image_key),
}


def install_florence2(
    patches: Any,
    setup_fn: Any,
    is_florence2_fn: Any,
    *,
    extra_targets: tuple[Any, ...] = (),
    quant: str | None = None,
) -> bool:
    """Install Florence-2 drop-in hooks for CUDA or Metal."""
    from functools import partial

    if not callable(getattr(_florence2, "supports_search", None)):
        return False
    loader = patches.loader(partial(setup_fn, quant=quant), is_florence2_fn)
    return bool(
        patches.install(
            *(
                ("transformers", cls, "from_pretrained", loader)
                for cls in (
                    "AutoModelForCausalLM",
                    "AutoModelForImageTextToText",
                    "Florence2ForConditionalGeneration",
                )
            ),
            *extra_targets,
            quant=quant,
        )
    )


def load_florence2_dropin(
    engine_cls: type[Any],
    packer_mod: Any,
    snapshot_path_fn: Callable[..., Path],
    cached_pack_fn: Callable[..., Path],
    pack_version_fn: Callable[[Path], Any],
    model: Any,
    ref: Any,
    options: dict[str, Any],
    quant: str | None = None,
) -> Any:
    """Pack and open a Florence-2 drop-in engine for CUDA or Metal."""
    source = snapshot_path_fn(ref, model, options)
    packed = cached_pack_fn(
        "florence2",
        source,
        packer_mod.pack_florence2,
        variant=pack_version_fn(source),
        version=packer_mod.PACK_VERSION,
    )
    return engine_cls(packed, tokenizer_json=source / "tokenizer.json", quant=quant)


def validate_florence2_row(prompt_ids: np.ndarray, pixels: Any) -> np.ndarray:
    """Validate normalized ``[3, 768, 768]`` image and single prompt token sequence."""
    prompt = np.ascontiguousarray(prompt_ids, dtype=np.int32)
    if tuple(pixels.shape) != (3, 768, 768) or prompt.ndim != 1 or not 0 < prompt.size <= 447:
        raise ValueError("expected a 768x768 Florence-2 image and a single token sequence")
    return prompt

