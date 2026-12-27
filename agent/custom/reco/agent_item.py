from __future__ import annotations

import csv
import json
import math
import re
import threading
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_recognition import CustomRecognition
from utils import logger

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INDEX_PATH = REPO_ROOT / "agent" / "dispatch-reward-index.npz"
DEFAULT_DIGIT_INDEX_PATH = REPO_ROOT / "agent" / "agent-item-digit-index.npz"
DEFAULT_RECORD_PATH = REPO_ROOT / "AgentItemReport.csv"
COUNT_OCR_NODE = "AgentItemCountOCR_Internal"
DEFAULT_COUNT_FALLBACKS = (170, 175)
DISPATCH_SOFT_THRESHOLD = 155
CSV_FIELDS = [
    "timestamp",
    "invocation_id",
    "mode",
    "acquisition_channel",
    "slot",
    "row",
    "column",
    "entity_type",
    "item_id",
    "item_name",
    "agent_id",
    "operator_id",
    "operator_name",
    "count",
    "count_score",
    "count_raw",
    "coarse_score",
    "match_score",
    "match_runner_up_agent_id",
    "match_runner_up_score",
    "match_margin",
    "match_scale",
    "refined",
    "refine_group",
    "refine_score",
    "refine_margin",
    "cell_box",
    "match_box",
    "item_center",
    "count_box",
    "index_path",
]

_CACHE_LOCK = threading.Lock()
_RECORD_LOCK = threading.Lock()
_INDEX_CACHE: dict[Path, tuple[int, int, "AgentIndex"]] = {}
_DIGIT_INDEX_CACHE: dict[Path, tuple[int, int, "DigitIndex"]] = {}


@dataclass(frozen=True)
class RefineGroup:
    group_id: str
    member_indices: tuple[int, ...]
    box: tuple[int, int, int, int]
    threshold: float
    min_margin: float
    expand_candidates: bool


@dataclass(frozen=True)
class AgentIndex:
    path: Path
    entity_type: str
    entity_types: np.ndarray
    agent_ids: np.ndarray
    operator_ids: np.ndarray
    operator_names: np.ndarray
    features: np.ndarray
    variants: tuple[tuple[float, np.ndarray], ...]
    feature_size: tuple[int, int]
    refine_groups: tuple[RefineGroup, ...]

    @cached_property
    def half_templates(self) -> tuple[tuple[np.ndarray, ...], ...]:
        # 补充索引合并后会生成新实例，缩略模板随实例更新。
        return tuple(
            tuple(cv2.resize(t, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for t in templates)
            for _, templates in self.variants
        )


@dataclass(frozen=True)
class DigitIndex:
    path: Path
    labels: np.ndarray
    features: np.ndarray
    feature_size: tuple[int, int]
    content_size: tuple[int, int]
    count_box: tuple[int, int, int, int]
    binary_threshold: int
    badge_threshold: int
    badge_close_kernel: tuple[int, int]


@dataclass(frozen=True)
class CountDigitCandidate:
    x: int
    y: int
    width: int
    height: int
    scores: dict[str, float]


@dataclass
class AgentMatch:
    index: int
    entity_type: str
    agent_id: str
    operator_id: str
    operator_name: str
    coarse_score: float
    match_score: float
    match_runner_up_agent_id: str
    match_runner_up_score: Optional[float]
    match_margin: Optional[float]
    match_scale: float
    match_box: tuple[int, int, int, int]
    item_center: tuple[float, float]
    refined: bool = False
    refine_group: str = ""
    refine_score: float = 0.0
    refine_margin: float = 0.0


@dataclass(frozen=True)
class LayoutCell:
    slot: int
    row: int
    column: int
    box: tuple[int, int, int, int]
    center: tuple[float, float]


def _resolve_path(value: Any, default: Path) -> Path:
    if value in (None, ""):
        return default.resolve()
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _resolve_record_path(value: Any) -> Path:
    path = _resolve_path(value, DEFAULT_RECORD_PATH)
    if not path.suffix:
        path = path.with_suffix(".csv")
    return path


def _template_array_key(scale: float) -> str:
    scale_percent = int(round(float(scale) * 100))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"NPZ 包含无效缩放比例: {scale}")
    if not math.isclose(float(scale) * 100, scale_percent, abs_tol=1e-4):
        raise ValueError(f"NPZ 缩放比例最多支持两位小数: {scale}")
    return f"templates_{scale_percent:03d}"


def _load_index(path: Path) -> AgentIndex:
    stat = path.stat()
    with _CACHE_LOCK:
        cached = _INDEX_CACHE.get(path)
        if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]

    with np.load(path, allow_pickle=False) as data:
        required = {
            "agent_ids",
            "operator_ids",
            "operator_names",
            "features_gray",
            "feature_size",
            "scales",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"NPZ 缺少字段: {sorted(missing)}")

        scales = [float(value) for value in data["scales"]]
        if not scales:
            raise ValueError("NPZ 至少需要一个模板缩放比例")
        template_keys = tuple(_template_array_key(scale) for scale in scales)
        if len(template_keys) != len(set(template_keys)):
            raise ValueError("NPZ scales 生成了重复模板键")
        missing_templates = set(template_keys) - set(data.files)
        if missing_templates:
            raise ValueError(f"NPZ 缺少模板数组: {sorted(missing_templates)}")

        entity_type = (
            str(data["entity_type"].item()) if "entity_type" in data.files else "agent"
        )
        agent_ids = (
            data["item_ids"].astype(str, copy=True)
            if "item_ids" in data.files
            else data["agent_ids"].astype(str, copy=True)
        )
        operator_names = (
            data["item_names"].astype(str, copy=True)
            if "item_names" in data.files
            else data["operator_names"].astype(str, copy=True)
        )
        operator_ids = (
            data["operator_ids"].astype(str, copy=True)
            if "operator_ids" in data.files
            else agent_ids.copy()
        )
        entity_types = (
            data["entity_types"].astype(str, copy=True)
            if "entity_types" in data.files
            else np.full(len(agent_ids), entity_type)
        )
        id_to_index = {
            str(item_id): position for position, item_id in enumerate(agent_ids)
        }
        refine_groups: list[RefineGroup] = []
        if "refine_groups_json" in data.files:
            raw_groups = json.loads(str(data["refine_groups_json"].item()))
            if not isinstance(raw_groups, list):
                raise ValueError("NPZ refine_groups_json 必须是数组")
            occupied: set[int] = set()
            for raw_group in raw_groups:
                group_id = str(raw_group.get("id", ""))
                member_ids = [str(value) for value in raw_group.get("item_ids", [])]
                unknown = set(member_ids) - set(id_to_index)
                if unknown:
                    raise ValueError(
                        f"NPZ 复核组 {group_id} 包含未知道具: {sorted(unknown)}"
                    )
                members = tuple(id_to_index[item_id] for item_id in member_ids)
                if len(members) < 2 or len(members) != len(set(members)):
                    raise ValueError(f"NPZ 复核组成员异常: {group_id}")
                overlap = occupied.intersection(members)
                if overlap:
                    raise ValueError(f"NPZ 复核组成员重复归组: {group_id}")
                occupied.update(members)
                box = tuple(int(value) for value in raw_group.get("box", []))
                if len(box) != 4:
                    raise ValueError(f"NPZ 复核组 box 异常: {group_id}")
                threshold = float(raw_group.get("threshold", 0.9))
                min_margin = float(raw_group.get("min_margin", 0.08))
                if not (
                    0 <= threshold <= 1
                    and 0 <= min_margin <= 1
                    and str(raw_group.get("mode", "color_ncc")) == "color_ncc"
                ):
                    raise ValueError(f"NPZ 复核组参数异常: {group_id}")
                refine_groups.append(
                    RefineGroup(
                        group_id=group_id,
                        member_indices=members,
                        box=box,
                        threshold=threshold,
                        min_margin=min_margin,
                        expand_candidates=bool(
                            raw_group.get("expand_candidates", True)
                        ),
                    )
                )

        index = AgentIndex(
            path=path,
            entity_type=entity_type,
            entity_types=entity_types,
            agent_ids=agent_ids,
            operator_ids=operator_ids,
            operator_names=operator_names,
            features=np.ascontiguousarray(data["features_gray"], dtype=np.float32),
            variants=tuple(
                (
                    scale,
                    np.ascontiguousarray(data[key], dtype=np.uint8),
                )
                for scale, key in zip(scales, template_keys)
            ),
            feature_size=tuple(int(value) for value in data["feature_size"]),
            refine_groups=tuple(refine_groups),
        )

    count = len(index.agent_ids)
    if not (
        len(index.entity_types)
        == len(index.operator_ids)
        == len(index.operator_names)
        == index.features.shape[0]
        == count
    ):
        raise ValueError("NPZ 中对象类型、元数据与特征数量不一致")
    invalid_entity_types = sorted(set(index.entity_types) - {"agent", "item"})
    if invalid_entity_types:
        raise ValueError(f"NPZ 包含无效对象类型: {invalid_entity_types}")
    if index.features.shape[1] != index.feature_size[0] * index.feature_size[1]:
        raise ValueError("NPZ 中 feature_size 与特征维数不一致")
    for _, templates in index.variants:
        if len(templates) != count or templates.ndim != 4 or templates.shape[-1] != 3:
            raise ValueError("NPZ 中完整模板数组尺寸异常")
        for group in index.refine_groups:
            x, y, width, height = group.box
            scale_width = int(round((x + width) * templates.shape[2] / 70))
            scale_height = int(round((y + height) * templates.shape[1] / 58))
            if x < 0 or y < 0 or width <= 0 or height <= 0:
                raise ValueError(f"NPZ 复核框异常: {group.group_id}")
            if scale_width > templates.shape[2] or scale_height > templates.shape[1]:
                raise ValueError(f"NPZ 复核框超出模板: {group.group_id}")

    with _CACHE_LOCK:
        _INDEX_CACHE[path] = (stat.st_mtime_ns, stat.st_size, index)
    # logger.info(
    #     f"【火眼金睛麻圆酱】已加载索引 {path}，类型 {index.entity_type}，条目数 {count}"
    # )
    return index


def _load_digit_index(path: Path) -> DigitIndex:
    stat = path.stat()
    with _CACHE_LOCK:
        cached = _DIGIT_INDEX_CACHE.get(path)
        if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]

    with np.load(path, allow_pickle=False) as data:
        required = {
            "labels",
            "features",
            "feature_size",
            "glyph_content_size",
            "count_box",
            "binary_threshold",
            "badge_threshold",
            "badge_close_kernel",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"数字 NPZ 缺少字段: {sorted(missing)}")
        index = DigitIndex(
            path=path,
            labels=data["labels"].astype(str, copy=True),
            features=np.ascontiguousarray(data["features"], dtype=np.float32),
            feature_size=tuple(int(value) for value in data["feature_size"]),
            content_size=tuple(int(value) for value in data["glyph_content_size"]),
            count_box=tuple(int(value) for value in data["count_box"]),
            binary_threshold=int(data["binary_threshold"].item()),
            badge_threshold=int(data["badge_threshold"].item()),
            badge_close_kernel=tuple(
                int(value) for value in data["badge_close_kernel"]
            ),
        )

    if index.features.ndim != 2 or len(index.labels) != len(index.features):
        raise ValueError("数字 NPZ 的标签与特征数量不一致")
    if index.features.shape[1] != index.feature_size[0] * index.feature_size[1]:
        raise ValueError("数字 NPZ 的 feature_size 与特征维数不一致")
    if set(index.labels) != set("0123456789"):
        raise ValueError("数字 NPZ 必须包含 0 至 9 的全部字形")
    if len(index.count_box) != 4:
        raise ValueError("数字 NPZ 的 count_box 尺寸异常")

    with _CACHE_LOCK:
        _DIGIT_INDEX_CACHE[path] = (stat.st_mtime_ns, stat.st_size, index)
    # logger.info(f"【火眼金睛麻圆酱】已加载数字索引 {path}，字形数 {len(index.labels)}")
    return index


def _parse_grid(value: Any) -> tuple[int, int]:
    if value in (None, 1, "1"):
        return 1, 1
    if isinstance(value, (list, tuple)) and len(value) == 2:
        columns, rows = int(value[0]), int(value[1])
        if columns > 0 and rows > 0:
            return columns, rows
    raise ValueError("grid 必须为 1 或 [列数, 行数]，例如 [4, 2]")


def _parse_auto_grid_hint(value: Any) -> tuple[int | None, int | None]:
    if value is None:
        return None, None
    if isinstance(value, (int, float, str)) and not isinstance(value, bool):
        columns = int(value)
        if columns > 0:
            return columns, None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        columns, rows = int(value[0]), int(value[1])
        if columns > 0 and rows > 0:
            return columns, rows
    raise ValueError("auto 模式的 grid 必须省略、为列数或为 [列数, 行数]")


def _parse_rect(value: Any, name: str) -> tuple[int, int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} 必须为 [x, y, w, h]")
    rect = tuple(int(item) for item in value)
    if rect[2] <= 0 or rect[3] <= 0:
        raise ValueError(f"{name} 的宽高必须大于 0")
    return rect


def _parse_feature_y_offsets(value: Any) -> tuple[int, ...]:
    if value is None:
        return (0,)
    if isinstance(value, (int, float)):
        values = [int(value)]
    elif isinstance(value, (list, tuple)):
        values = [int(item) for item in value]
    else:
        raise ValueError("feature_y_offsets 必须是整数或整数数组")
    offsets = tuple(dict.fromkeys(values))
    if not offsets or len(offsets) > 32:
        raise ValueError("feature_y_offsets 必须包含 1 至 32 项")
    if any(abs(offset) > 64 for offset in offsets):
        raise ValueError("feature_y_offsets 的绝对值不能超过 64")
    return offsets


def _clip_rect(
    rect: tuple[int, int, int, int], image: np.ndarray
) -> tuple[int, int, int, int] | None:
    x, y, width, height = rect
    image_height, image_width = image.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(image_width, x + width)
    y2 = min(image_height, y + height)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2 - x1, y2 - y1


def _relative_rect(
    center: tuple[float, float], value: Any, name: str
) -> tuple[int, int, int, int]:
    offset_x, offset_y, width, height = _parse_rect(value, name)
    return (
        int(round(center[0] + offset_x)),
        int(round(center[1] + offset_y)),
        width,
        height,
    )


def _crop(image: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = rect
    return image[y : y + height, x : x + width]


def _normalized_gray_feature(
    image: np.ndarray, expected_size: tuple[int, int]
) -> np.ndarray:
    expected_width, expected_height = expected_size
    if image.shape[:2] != (expected_height, expected_width):
        raise ValueError(
            f"特征裁剪应为 {expected_width}x{expected_height}，实际为 "
            f"{image.shape[1]}x{image.shape[0]}"
        )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    vector = gray.astype(np.float32).reshape(-1)
    vector -= float(vector.mean())
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        raise ValueError("特征裁剪没有有效对比度")
    return vector / norm


def _normalized_color_feature(image: np.ndarray) -> np.ndarray:
    vector = image.astype(np.float32).reshape(-1)
    vector -= float(vector.mean())
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        raise ValueError("彩色复核区域没有有效对比度")
    return np.ascontiguousarray(vector / norm, dtype=np.float32)


def _top_indices(scores: np.ndarray, count: int) -> np.ndarray:
    count = min(max(1, count), len(scores))
    if count == len(scores):
        return np.argsort(scores)[::-1]
    partition = np.argpartition(scores, -count)[-count:]
    return partition[np.argsort(scores[partition])[::-1]]


def _heart_candidates(patch: np.ndarray, index: AgentIndex) -> list[int]:
    half = cv2.resize(patch, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    scores = np.full(len(index.agent_ids), -1., np.float32)
    for templates in index.half_templates:
        if not templates or half.shape[0] < templates[0].shape[0] or half.shape[1] < templates[0].shape[1]:
            continue
        for i, template in enumerate(templates):
            peak = cv2.minMaxLoc(cv2.matchTemplate(half, template, cv2.TM_CCOEFF_NORMED))[1]
            if peak > scores[i]:
                scores[i] = peak
    return _top_indices(scores, 14).tolist()


def _match_rejection_reason(
    match_score: float,
    match_margin: Optional[float],
    params: dict,
) -> str | None:
    strong_threshold = float(params.get("match_threshold", 0.90))
    low_value = params.get("match_low_threshold")
    if low_value in (None, ""):
        return "match-score-below-threshold" if match_score < strong_threshold else None

    low_threshold = float(low_value)
    min_margin = float(params.get("match_min_margin", 0.08))
    if not (
        math.isfinite(strong_threshold)
        and math.isfinite(low_threshold)
        and math.isfinite(min_margin)
        and 0.0 <= low_threshold <= strong_threshold <= 1.0
        and 0.0 <= min_margin <= 1.0
    ):
        raise ValueError(
            "match_low_threshold 必须在 0 到 match_threshold 之间，"
            "match_threshold 和 match_min_margin 必须在 0 到 1 之间"
        )
    if match_score >= strong_threshold:
        return None
    if match_score < low_threshold:
        return "match-score-below-threshold"
    if match_margin is None or match_margin < min_margin:
        return "match-margin-below-threshold"
    return None


def recognize_agent_in_cell(
    image: np.ndarray,
    center: tuple[float, float],
    index: AgentIndex,
    params: dict,
) -> tuple[AgentMatch | None, dict]:
    feature_rect = _parse_rect(
        params.get("feature_box", [-24, -27, 48, 44]),
        "feature_box",
    )
    if feature_rect[2:] != index.feature_size:
        return None, {"reason": "feature-size-mismatch"}

    coarse_scores: np.ndarray | None = None
    coarse_offsets = np.zeros(len(index.agent_ids), dtype=np.int32)
    for offset_y in _parse_feature_y_offsets(params.get("feature_y_offsets")):
        feature_box = _relative_rect(
            center,
            [feature_rect[0], feature_rect[1] + offset_y, *feature_rect[2:]],
            "feature_box",
        )
        feature_box = _clip_rect(feature_box, image)
        if feature_box is None or feature_box[2:] != index.feature_size:
            continue
        feature = _normalized_gray_feature(
            _crop(image, feature_box), index.feature_size
        )
        scores = feature @ index.features.T
        if coarse_scores is None:
            coarse_scores = scores
            coarse_offsets.fill(offset_y)
            continue
        improved = scores > coarse_scores
        coarse_scores[improved] = scores[improved]
        coarse_offsets[improved] = offset_y

    if coarse_scores is None:
        return None, {"reason": "feature-box-out-of-range"}
    heart = params.get("snapshot_list") == "tab3-2" and index.entity_type == "agent"
    match_box = _relative_rect(
        center,
        params.get("match_search_box", [-41, -38, 82, 71]),
        "match_search_box",
    )
    match_box = _clip_rect(match_box, image)
    if match_box is None:
        return None, {"reason": "match-box-out-of-range"}
    search = _crop(image, match_box)

    best: tuple[float, int, float, tuple[int, int], tuple[int, int]] | None = None
    best_by_candidate: dict[
        int, tuple[float, int, float, tuple[int, int], tuple[int, int]]
    ] = {}
    best_patch, best_factor = search, 1.0

    def match_at_scale(patch, factor):
        nonlocal best, best_patch, best_factor
        if heart:
            candidates = _heart_candidates(patch, index)
        else:
            candidates = _top_indices(coarse_scores, int(params.get("top_k", 5))).tolist()
        candidate_set = set(candidates)
        for group in index.refine_groups:
            if group.expand_candidates and candidate_set.intersection(group.member_indices):
                for member in group.member_indices:
                    if member not in candidate_set:
                        candidates.append(member)
                        candidate_set.add(member)
        for candidate in candidates:
            for scale, templates in index.variants:
                height, width = templates.shape[1:3]
                if patch.shape[0] < height or patch.shape[1] < width:
                    continue
                matched = cv2.matchTemplate(patch, templates[candidate], cv2.TM_CCOEFF_NORMED)
                _, score, _, location = cv2.minMaxLoc(matched)
                current = (score, candidate, scale / factor, location, (width, height))
                previous = best_by_candidate.get(candidate)
                if previous is None or score > previous[0]:
                    best_by_candidate[candidate] = current
                if best is None or score > best[0]:
                    best = current
                    best_patch, best_factor = patch, factor

    match_at_scale(search, 1.0)
    if heart and best is not None and best[0] >= .60:
        # 每档缩放独立粗排，同一密探只取最高精匹配分数。
        runner = max((m[0] for i, m in best_by_candidate.items() if i != best[1]), default=None)
        margin = best[0] - runner if runner is not None else None
        if _match_rejection_reason(best[0], margin, params):
            pivot = (center[0] - match_box[0], center[1] - match_box[1])
            for factor in (.95, 1.05):
                transform = cv2.getRotationMatrix2D(pivot, 0, factor)
                patch = cv2.warpAffine(search, transform, match_box[2:], borderMode=cv2.BORDER_REPLICATE)
                match_at_scale(patch, factor)

    if best is None:
        return None, {"reason": "no-template-fit"}

    match_score, best_index, best_scale, location, template_size = best
    refined = False
    refine_group_id = ""
    refine_score = 0.0
    refine_margin = 0.0
    refine_group = next(
        (group for group in index.refine_groups if best_index in group.member_indices),
        None,
    )
    if refine_group is not None and bool(params.get("enable_refine", True)):
        # Refine each member using that member's own full-template alignment.
        #
        # Previously all members reused the provisional location of the initial
        # full-template winner.  For visually similar groups (for example the
        # six elemental 金锁), a one-pixel alignment preference for the wrong
        # provisional winner can strongly bias the small color refine ROI.
        #
        # `refine_alignment_radius` optionally adds a tiny local search around
        # each member's own full-template location while keeping the existing
        # normalized-color feature and therefore the existing NPZ thresholds.
        alignment_radius = int(params.get("refine_alignment_radius", 0))
        if alignment_radius < 0 or alignment_radius > 8:
            raise ValueError("refine_alignment_radius 必须位于 [0, 8]")

        base_x, base_y, base_width, base_height = refine_group.box
        refine_candidates: list[
            tuple[
                float,
                int,
                tuple[int, int],
                float,
                float,
                tuple[int, int],
            ]
        ] = []

        for member in refine_group.member_indices:
            candidate_match = best_by_candidate.get(member)
            if candidate_match is None:
                continue

            (
                candidate_full_score,
                _,
                candidate_scale,
                candidate_location,
                candidate_template_size,
            ) = candidate_match
            candidate_templates = next(
                templates
                for scale, templates in index.variants
                if math.isclose(scale, candidate_scale, abs_tol=1e-6)
            )
            candidate_template = candidate_templates[member]
            template_width, template_height = candidate_template_size

            refine_x1 = int(round(base_x * template_width / 70))
            refine_y1 = int(round(base_y * template_height / 58))
            refine_x2 = int(round((base_x + base_width) * template_width / 70))
            refine_y2 = int(round((base_y + base_height) * template_height / 58))
            refine_x2 = max(refine_x1 + 1, min(template_width, refine_x2))
            refine_y2 = max(refine_y1 + 1, min(template_height, refine_y2))

            template_feature = _normalized_color_feature(
                candidate_template[
                    refine_y1:refine_y2,
                    refine_x1:refine_x2,
                ]
            )

            max_location_x = search.shape[1] - template_width
            max_location_y = search.shape[0] - template_height
            best_refine: tuple[float, tuple[int, int]] | None = None

            for offset_y in range(-alignment_radius, alignment_radius + 1):
                query_y = candidate_location[1] + offset_y
                if query_y < 0 or query_y > max_location_y:
                    continue
                for offset_x in range(-alignment_radius, alignment_radius + 1):
                    query_x = candidate_location[0] + offset_x
                    if query_x < 0 or query_x > max_location_x:
                        continue

                    query_template = search[
                        query_y : query_y + template_height,
                        query_x : query_x + template_width,
                    ]
                    query_feature = _normalized_color_feature(
                        query_template[
                            refine_y1:refine_y2,
                            refine_x1:refine_x2,
                        ]
                    )
                    score = float(query_feature @ template_feature)
                    offset = (offset_x, offset_y)
                    current_refine = (score, offset)
                    if best_refine is None:
                        best_refine = current_refine
                        continue

                    # Prefer the higher score.  For an effectively tied score,
                    # prefer the smaller adjustment so the result stays close
                    # to the full-template alignment.
                    if score > best_refine[0] + 1e-7:
                        best_refine = current_refine
                    elif abs(score - best_refine[0]) <= 1e-7:
                        current_distance = abs(offset_x) + abs(offset_y)
                        best_distance = abs(best_refine[1][0]) + abs(best_refine[1][1])
                        if current_distance < best_distance:
                            best_refine = current_refine

            if best_refine is None:
                continue

            refine_candidates.append(
                (
                    best_refine[0],
                    member,
                    best_refine[1],
                    float(candidate_full_score),
                    float(candidate_scale),
                    candidate_location,
                )
            )

        if len(refine_candidates) < 2:
            return None, {
                "best_agent_id": str(index.agent_ids[best_index]),
                "coarse_score": float(coarse_scores[best_index]),
                "match_score": match_score,
                "match_scale": best_scale,
                "refined": True,
                "refine_group": refine_group.group_id,
                "refine_score": 0.0,
                "refine_margin": 0.0,
                "reason": "refine-candidates-insufficient",
            }

        refine_candidates.sort(key=lambda item: item[0], reverse=True)
        refine_score, refined_index = refine_candidates[0][:2]
        refine_margin = refine_score - refine_candidates[1][0]
        refine_group_id = refine_group.group_id

        diagnostics = {
            "best_agent_id": str(index.agent_ids[best_index]),
            "coarse_score": float(coarse_scores[best_index]),
            "match_score": match_score,
            "match_scale": best_scale,
            "refined": True,
            "refine_group": refine_group_id,
            "refine_score": refine_score,
            "refine_margin": refine_margin,
            "refine_best_item_id": str(index.agent_ids[refined_index]),
            "refine_runner_up_item_id": str(index.agent_ids[refine_candidates[1][1]]),
            "refine_runner_up_score": refine_candidates[1][0],
            "refine_alignment_radius": alignment_radius,
            "refine_candidates": [
                {
                    "item_id": str(index.agent_ids[member]),
                    "score": score,
                    "full_match_score": full_score,
                    "full_match_scale": candidate_scale,
                    "full_match_location": list(candidate_location),
                    "refine_alignment_offset": list(offset),
                }
                for (
                    score,
                    member,
                    offset,
                    full_score,
                    candidate_scale,
                    candidate_location,
                ) in refine_candidates
            ],
        }

        refine_threshold = float(params.get("refine_threshold", refine_group.threshold))
        min_refine_margin = float(
            params.get("refine_min_margin", refine_group.min_margin)
        )
        if not (
            math.isfinite(refine_threshold)
            and math.isfinite(min_refine_margin)
            and 0.0 <= refine_threshold <= 1.0
            and 0.0 <= min_refine_margin <= 1.0
        ):
            raise ValueError("refine_threshold 和 refine_min_margin 必须位于 [0, 1]")
        if refine_score < refine_threshold:
            diagnostics["reason"] = "refine-score-below-threshold"
            return None, diagnostics
        if refine_margin < min_refine_margin:
            diagnostics["reason"] = "refine-margin-below-threshold"
            return None, diagnostics

        selected = best_by_candidate.get(refined_index)
        if selected is None:
            raise RuntimeError(
                f"复核候选未进入完整匹配: {index.agent_ids[refined_index]}"
            )
        best = selected
        match_score, best_index, best_scale, location, template_size = best
        refined = True

    coarse_score = float(coarse_scores[best_index])
    runner_up = max(
        (
            candidate_match
            for candidate_index, candidate_match in best_by_candidate.items()
            if candidate_index != best_index
        ),
        key=lambda candidate_match: candidate_match[0],
        default=None,
    )
    runner_up_agent_id = (
        str(index.agent_ids[runner_up[1]]) if runner_up is not None else ""
    )
    runner_up_score = runner_up[0] if runner_up is not None else None
    match_margin = (
        match_score - runner_up_score if runner_up_score is not None else None
    )
    diagnostics = {
        "best_agent_id": str(index.agent_ids[best_index]),
        "coarse_score": coarse_score,
        "match_score": match_score,
        "match_runner_up_agent_id": runner_up_agent_id,
        "match_runner_up_score": runner_up_score,
        "match_margin": match_margin,
        "match_scale": best_scale,
        "refined": refined,
        "refine_group": refine_group_id,
        "refine_score": refine_score,
        "refine_margin": refine_margin,
    }
    if heart and coarse_score < float(params.get("coarse_threshold", 0.0)):
        # 水平偏移也会使初始灰度特征失效，在精匹配位置复核。
        x = location[0] + (template_size[0] - index.feature_size[0]) // 2
        y = location[1] + (template_size[1] - index.feature_size[1]) // 2
        feature = _crop(best_patch, (x, y, *index.feature_size))
        if feature.shape[:2] == index.feature_size[::-1] and np.ptp(cv2.cvtColor(feature, cv2.COLOR_BGR2GRAY)):
            aligned = _normalized_gray_feature(feature, index.feature_size)
            coarse_score = diagnostics["coarse_score"] = float(aligned @ index.features[best_index])
    if coarse_score < float(params.get("coarse_threshold", 0.0)):
        diagnostics["reason"] = "coarse-score-below-threshold"
        return None, diagnostics
    if refined:
        # A successful refine has already resolved the within-group ambiguity.
        # Keep a full-template floor to reject unrelated content, but do not
        # re-apply the global runner-up margin: that margin can be negative
        # simply because the pre-refine winner belonged to another group member.
        low_value = params.get("match_low_threshold")
        refined_match_floor = (
            float(params.get("match_threshold", 0.90))
            if low_value in (None, "")
            else float(low_value)
        )
        if (
            not math.isfinite(refined_match_floor)
            or not 0.0 <= refined_match_floor <= 1.0
        ):
            raise ValueError("refine 后的完整模板最低阈值必须位于 [0, 1]")
        if match_score < refined_match_floor:
            diagnostics["reason"] = "match-score-below-threshold-after-refine"
            return None, diagnostics
    else:
        match_rejection_reason = _match_rejection_reason(
            match_score, match_margin, params
        )
        if match_rejection_reason is not None:
            diagnostics["reason"] = match_rejection_reason
            return None, diagnostics

    absolute_match_box = (
        match_box[0] + location[0],
        match_box[1] + location[1],
        template_size[0],
        template_size[1],
    )
    template_feature_x = (template_size[0] - index.feature_size[0]) // 2
    template_feature_y = (template_size[1] - index.feature_size[1]) // 2
    item_center = (
        float(absolute_match_box[0] + template_feature_x - feature_rect[0]),
        float(absolute_match_box[1] + template_feature_y - feature_rect[1]),
    )
    if best_factor != 1:
        ratio = 1 / best_factor
        item_center = tuple(round(c + (p - c) * ratio) for c, p in zip(center, item_center))
        absolute_match_box = (
            round(center[0] + (absolute_match_box[0] - center[0]) * ratio),
            round(center[1] + (absolute_match_box[1] - center[1]) * ratio),
            round(template_size[0] * ratio), round(template_size[1] * ratio),
        )
    diagnostics["coarse_feature_y_offset"] = int(coarse_offsets[best_index])
    diagnostics["item_center"] = list(item_center)
    return (
        AgentMatch(
            index=best_index,
            entity_type=str(index.entity_types[best_index]),
            agent_id=str(index.agent_ids[best_index]),
            operator_id=str(index.operator_ids[best_index]),
            operator_name=str(index.operator_names[best_index]),
            coarse_score=coarse_score,
            match_score=match_score,
            match_runner_up_agent_id=runner_up_agent_id,
            match_runner_up_score=runner_up_score,
            match_margin=match_margin,
            match_scale=best_scale,
            match_box=absolute_match_box,
            item_center=item_center,
            refined=refined,
            refine_group=refine_group_id,
            refine_score=refine_score,
            refine_margin=refine_margin,
        ),
        diagnostics,
    )


def _ocr_results(detail: Any) -> list[Any]:
    if not detail:
        return []
    results = getattr(detail, "filtered_results", None)
    if results is None:
        results = getattr(detail, "filterd_results", None)
    if not results:
        best = getattr(detail, "best_result", None)
        return [best] if best else []
    return list(results)


def _normalize_digits(text: str) -> str:
    output: list[str] = []
    for character in str(text):
        try:
            output.append(str(unicodedata.digit(character)))
        except (TypeError, ValueError):
            output.append(character)
    match = re.search(r"\d+", "".join(output))
    return match.group(0) if match else ""


def _normalized_digit_feature(
    glyph: np.ndarray,
    feature_size: tuple[int, int],
    content_size: tuple[int, int],
) -> np.ndarray:
    height, width = glyph.shape
    content_width, content_height = content_size
    scale = min(content_width / width, content_height / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(
        glyph,
        (resized_width, resized_height),
        interpolation=cv2.INTER_NEAREST,
    )

    feature_width, feature_height = feature_size
    canvas = np.zeros((feature_height, feature_width), dtype=np.uint8)
    x = (feature_width - resized_width) // 2
    y = (feature_height - resized_height) // 2
    canvas[y : y + resized_height, x : x + resized_width] = resized
    vector = canvas.astype(np.float32).reshape(-1) / 255.0
    vector -= float(vector.mean())
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        raise ValueError("数量字形没有有效前景")
    return np.ascontiguousarray(vector / norm, dtype=np.float32)


def _extract_count_digit_candidates(
    image: np.ndarray,
    center: tuple[float, float],
    params: dict,
) -> tuple[list[CountDigitCandidate], tuple[int, int, int, int]]:
    digit_index_path = _resolve_path(
        params.get("digit_index_path"), DEFAULT_DIGIT_INDEX_PATH
    )
    index = _load_digit_index(digit_index_path)
    count_box = _relative_rect(
        center,
        params.get("count_box", list(index.count_box)),
        "count_box",
    )
    clipped_box = _clip_rect(count_box, image)
    if clipped_box is None or clipped_box[2:] != count_box[2:]:
        return [], count_box

    crop = _crop(image, clipped_box)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    binary_threshold = int(params.get("count_binary_threshold", index.binary_threshold))
    badge_threshold = int(params.get("count_badge_threshold", index.badge_threshold))
    kernel_width, kernel_height = index.badge_close_kernel
    dark_badge = np.where(gray < badge_threshold, 255, 0).astype(np.uint8)
    badge = cv2.morphologyEx(
        dark_badge,
        cv2.MORPH_CLOSE,
        np.ones((kernel_height, kernel_width), dtype=np.uint8),
    )
    binary = np.where((gray >= binary_threshold) & (badge > 0), 255, 0).astype(np.uint8)
    component_count, component_labels, stats, _ = cv2.connectedComponentsWithStats(
        binary
    )

    groups: list[dict] = []
    width, height = clipped_box[2], clipped_box[3]
    for component in range(1, component_count):
        glyph_x, glyph_y, glyph_width, glyph_height, area = (
            int(value) for value in stats[component]
        )
        touches_edge = (
            glyph_x == 0
            or glyph_y == 0
            or glyph_x + glyph_width == width
            or glyph_y + glyph_height == height
        )
        if touches_edge:
            continue
        if not (
            glyph_y >= 11
            and 1 <= glyph_width <= 18
            and 5 <= glyph_height <= 30
            and 8 <= area <= 250
        ):
            continue
        target = next(
            (
                group
                for group in groups
                if min(glyph_x + glyph_width, group["x"] + group["width"])
                - max(glyph_x, group["x"])
                >= 1
            ),
            None,
        )
        if target is None:
            groups.append(
                {
                    "x": glyph_x,
                    "y": glyph_y,
                    "width": glyph_width,
                    "height": glyph_height,
                    "area": area,
                    "components": [component],
                }
            )
            continue
        x1 = min(target["x"], glyph_x)
        y1 = min(target["y"], glyph_y)
        x2 = max(target["x"] + target["width"], glyph_x + glyph_width)
        y2 = max(target["y"] + target["height"], glyph_y + glyph_height)
        target.update(
            x=x1,
            y=y1,
            width=x2 - x1,
            height=y2 - y1,
            area=target["area"] + area,
        )
        target["components"].append(component)

    groups = [
        group
        for group in groups
        if 1 <= group["width"] <= 18
        and 12 <= group["height"] <= 20
        and 8 <= group["area"] <= 250
    ]
    groups.sort(key=lambda group: group["x"])
    if groups:
        run = [groups[-1]]
        for previous in reversed(groups[:-1]):
            following = run[-1]
            gap = following["x"] - (previous["x"] + previous["width"])
            previous_bottom = previous["y"] + previous["height"]
            following_bottom = following["y"] + following["height"]
            max_gap = 5
            # Scale narrow-digit spacing only for the standard bag crop;
            # custom crops (including experience-book stock) keep their calibration.
            if count_box[2:] == index.count_box[2:]:
                max_gap = max(
                    max_gap, round(min(previous["height"], following["height"]) * 0.45)
                )
            if gap > max_gap or abs(previous_bottom - following_bottom) > 5:
                break
            run.append(previous)
        groups = list(reversed(run))

    candidates: list[CountDigitCandidate] = []
    for group in groups:
        glyph_x, glyph_y = group["x"], group["y"]
        glyph_width, glyph_height = group["width"], group["height"]
        region = component_labels[
            glyph_y : glyph_y + glyph_height,
            glyph_x : glyph_x + glyph_width,
        ]
        glyph = np.where(np.isin(region, group["components"]), 255, 0).astype(np.uint8)
        feature = _normalized_digit_feature(
            glyph, index.feature_size, index.content_size
        )
        similarities = index.features @ feature
        candidates.append(
            CountDigitCandidate(
                x=glyph_x,
                y=glyph_y,
                width=glyph_width,
                height=glyph_height,
                scores={
                    digit: float(similarities[index.labels == digit].max())
                    for digit in "0123456789"
                },
            )
        )
    return candidates, clipped_box


def _digit_candidates_to_result(
    candidates: list[CountDigitCandidate],
    clipped_box: tuple[int, int, int, int],
    params: dict,
) -> tuple[Optional[int], float, str, tuple[int, int, int, int]]:
    max_digits = max(1, int(params.get("count_max_digits", 6)))
    if not candidates or len(candidates) > max_digits:
        return None, 0.0, "", clipped_box

    digit_threshold = float(params.get("count_digit_threshold", 0.45))
    leading_score = max(candidates[0].scores.values())
    following_scores = [max(candidate.scores.values()) for candidate in candidates[1:]]
    if (
        len(candidates) >= 4
        and candidates[0].width >= 15
        and leading_score < digit_threshold
        and all(score >= digit_threshold for score in following_scores)
    ):
        candidates = candidates[1:]

    digits: list[str] = []
    scores: list[float] = []
    for index, candidate in enumerate(candidates):
        digit, score = max(candidate.scores.items(), key=lambda item: item[1])
        if index == 0 and len(candidates) > 1 and digit == "0":
            nonzero_digit, nonzero_score = max(
                (
                    (candidate_digit, candidate_score)
                    for candidate_digit, candidate_score in candidate.scores.items()
                    if candidate_digit != "0"
                ),
                key=lambda item: item[1],
            )
            if nonzero_score >= digit_threshold and score - nonzero_score <= 0.05:
                digit, score = nonzero_digit, nonzero_score
        if score < digit_threshold:
            return None, score, "".join(digits), clipped_box
        digits.append(digit)
        scores.append(score)

    raw = "".join(digits)
    try:
        return int(raw), min(scores), raw, clipped_box
    except ValueError:
        return None, min(scores), raw, clipped_box


def recognize_count_digits(
    image: np.ndarray,
    center: tuple[float, float],
    params: dict,
) -> tuple[Optional[int], float, str, tuple[int, int, int, int]]:
    candidates, clipped_box = _extract_count_digit_candidates(image, center, params)
    return _digit_candidates_to_result(candidates, clipped_box, params)


def _run_count_ocr(
    context: Context,
    image: np.ndarray,
    model: str,
    threshold: float,
) -> tuple[str, float, str] | None:
    override = {
        COUNT_OCR_NODE: {
            "recognition": {
                "type": "OCR",
                "param": {
                    "model": model,
                    "only_rec": True,
                    "threshold": 0.1,
                },
            }
        }
    }
    detail = context.run_recognition(COUNT_OCR_NODE, image, override)
    candidates: list[tuple[str, float, str]] = []
    for result in _ocr_results(detail):
        raw = str(getattr(result, "text", ""))
        digits = _normalize_digits(raw)
        score = float(getattr(result, "score", 0.0))
        if digits and score >= threshold:
            candidates.append((digits, score, raw))
    return (
        max(candidates, key=lambda item: (item[1], len(item[0])))
        if candidates
        else None
    )


def recognize_count_ocr(
    context: Context,
    image: np.ndarray,
    center: tuple[float, float],
    params: dict,
) -> tuple[Optional[int], float, str, tuple[int, int, int, int]]:
    wide_box = _relative_rect(
        center,
        params.get("count_box", [5, 23, 47, 28]),
        "count_box",
    )
    clipped_wide = _clip_rect(wide_box, image)
    if clipped_wide is None:
        return None, 0.0, "", wide_box

    scale = max(1, int(params.get("count_ocr_scale", 4)))
    threshold = float(params.get("count_ocr_threshold", 0.45))
    model = str(params.get("count_ocr_model", ""))

    wide = _crop(image, clipped_wide)
    wide_gray = cv2.cvtColor(wide, cv2.COLOR_BGR2GRAY)
    wide_prepared = cv2.resize(
        cv2.cvtColor(wide_gray, cv2.COLOR_GRAY2BGR),
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )
    candidates: list[tuple[str, float, str]] = []
    wide_result = _run_count_ocr(context, wide_prepared, model, threshold)
    if wide_result:
        candidates.append(wide_result)

    tight_box = _relative_rect(
        center,
        params.get("count_tight_box", [25, 26, 27, 24]),
        "count_tight_box",
    )
    clipped_tight = _clip_rect(tight_box, image)
    if clipped_tight is not None:
        tight = _crop(image, clipped_tight)
        tight_gray = cv2.cvtColor(tight, cv2.COLOR_BGR2GRAY)
        tight_gray = cv2.copyMakeBorder(
            tight_gray, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=0
        )
        tight_prepared = cv2.resize(
            cv2.cvtColor(tight_gray, cv2.COLOR_GRAY2BGR),
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )
        tight_result = _run_count_ocr(context, tight_prepared, model, threshold)
        if tight_result:
            candidates.append(tight_result)

    if not candidates:
        return None, 0.0, "", clipped_wide

    # Length bonus preserves 12/300 from the wide crop when a tight crop sees
    # only the last digit with nearly identical confidence.
    digits, score, raw = max(
        candidates, key=lambda item: (item[1] + 0.015 * len(item[0]), len(item[0]))
    )
    try:
        return int(digits), score, raw, clipped_wide
    except ValueError:
        return None, score, raw, clipped_wide


def recognize_count(
    context: Context | None,
    image: np.ndarray,
    center: tuple[float, float],
    params: dict,
    readings: list[dict] | None = None,
) -> tuple[Optional[int], float, str, tuple[int, int, int, int]]:
    mode = str(params.get("count_mode", "digit_template")).strip().lower()
    if mode in {"digit", "digits", "digit_template", "template"}:
        primary_threshold = params.get("count_binary_threshold")
        if primary_threshold is None:
            index = _load_digit_index(_resolve_path(params.get("digit_index_path"), DEFAULT_DIGIT_INDEX_PATH))
            primary_threshold = index.binary_threshold
        primary_threshold = int(primary_threshold)
        primary_result = recognize_count_digits(image, center, params)
        if readings is not None:
            readings.append({
                "count": primary_result[0], "score": primary_result[1],
                "raw": primary_result[2], "count_box": primary_result[3], "source": "primary",
                "threshold": primary_threshold,
            })
        result = primary_result

        fallback_value = params.get("count_binary_fallback_thresholds", DEFAULT_COUNT_FALLBACKS)
        if not isinstance(fallback_value, (list, tuple)):
            raise ValueError("count_binary_fallback_thresholds 必须是整数数组")
        attempted = {primary_threshold}
        fallback_results = []
        for value in fallback_value:
            threshold = int(value)
            if not 0 <= threshold <= 255:
                raise ValueError("count_binary_fallback_thresholds 必须位于 [0, 255]")
            if threshold in attempted:
                continue
            attempted.add(threshold)
            fallback_params = dict(params)
            fallback_params["count_binary_threshold"] = threshold
            fallback_result = recognize_count_digits(image, center, fallback_params)
            fallback_results.append(fallback_result)
            if readings is not None:
                readings.append({
                    "count": fallback_result[0], "score": fallback_result[1],
                    "raw": fallback_result[2], "count_box": fallback_result[3],
                    "source": "fallback", "threshold": threshold,
                })

        # Probe every threshold for diagnostics without changing the selected value.
        if primary_result[0] is not None and len(primary_result[2]) > 1:
            return primary_result
        for fallback_result in fallback_results:
            if primary_result[0] is None and fallback_result[0] is not None:
                return fallback_result
            if fallback_result[1] > result[1]:
                result = fallback_result
        if result[0] is None:
            return result

        if primary_result[0] is None:
            return result

        fallback_min_score = float(params.get("count_fallback_min_score", 0.78))
        if not math.isfinite(fallback_min_score) or not 0 <= fallback_min_score <= 1:
            raise ValueError("count_fallback_min_score 必须位于 [0, 1]")
        longer = [
            fallback
            for fallback in fallback_results
            if fallback[0] is not None
            and len(fallback[2]) > len(primary_result[2])
            and fallback[1] >= fallback_min_score
        ]
        if longer:
            return max(longer, key=lambda fallback: (len(fallback[2]), fallback[1]))
        return primary_result
    if mode == "ocr":
        if context is None:
            count_box = _relative_rect(
                center,
                params.get("count_box", [5, 23, 47, 28]),
                "count_box",
            )
            return None, 0.0, "", count_box
        return recognize_count_ocr(context, image, center, params)
    raise ValueError(f"不支持的 count_mode: {mode}")


def _bag_count_vote(first: int | None, second: int | None, template: int | None) -> int | None:
    if first is None or first < 1 or first > 99999999 or first != second:
        return None
    if template is not None and template != first:
        return None
    return first


def _run_bag_count_ocr(context: Context, image: np.ndarray, node: str) -> tuple[int | None, float, str]:
    detail = context.run_recognition(node, image)
    candidates = []
    for result in _ocr_results(detail):
        raw = unicodedata.normalize("NFKC", str(getattr(result, "text", ""))).strip()
        score = float(getattr(result, "score", 0))
        if re.fullmatch(r"[0-9]{1,8}", raw) and math.isfinite(score) and score >= 0.45 and int(raw) >= 1:
            candidates.append((int(raw), score, raw))
    return max(candidates, key=lambda value: value[1]) if candidates else (None, 0.0, "")


def _read_count_crops(context: Context, image: np.ndarray, box: tuple[int, int, int, int],
                      readings: list[dict], template: int | None) -> list[tuple[int | None, float, str]]:
    crop = _crop(image, box)
    results = []
    for node, rect, source in (
        ("背包数量-紧框OCR", (8, 12, 76, 26), "primary"),
        ("背包数量-胶囊OCR", (8, 14, 76, 23), "fallback"),
    ):
        x, y, width, height = rect
        part = crop[y:y+height, x:x+width]
        if part.shape[:2] != (height, width):
            results.append((None, 0.0, ""))
            continue
        prepared = cv2.resize(part, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        result = _run_bag_count_ocr(context, prepared, node)
        results.append(result)
        readings.append(dict(count=result[0], score=result[1], raw=result[2], source=source,
                             count_box=(box[0]+x, box[1]+y, width, height), _template_count=template))
    return results


def recognize_bag_count(
    context: Context | None, image: np.ndarray, matched: AgentMatch,
    params: dict, readings: list[dict],
) -> tuple[int | None, float, str, tuple[int, int, int, int]]:
    """原投票为空时，笔画与最终模板一致即可补票，否则须有读数支持且与 OCR 无冲突。"""
    template_params = {**params, "count_mode": "digit_template"}
    template_readings: list[dict] = []
    template, _, _, box = recognize_count(
        context, image, matched.item_center, template_params, readings=template_readings,
    )
    if context is None or _clip_rect(box, image) != box:
        readings.extend(template_readings)
        return None, 0.0, "", box
    results = _read_count_crops(context, image, box, readings, template)
    readings.extend(template_readings)
    count = _bag_count_vote(results[0][0], results[1][0], template)
    if count is None:
        from custom.reco.bag_digits import read_count

        window = _relative_rect(matched.item_center, (-22, 25, 72, 27), "count_box")
        if _clip_rect(window, image) == window:
            ncc = read_count(_crop(image, window))
            readings[0]["_ncc_count"] = ncc
            ocr_counts = (results[0][0], results[1][0])
            if ncc and (
                template == ncc
                or (all(n in (None, ncc) for n in ocr_counts)
                    and (ncc in ocr_counts or any(r["count"] == ncc for r in template_readings)))
            ):
                count = ncc
    return count, min(result[1] for result in results), str(count) if count is not None else "", box


def confirm_dispatch_count(
    context: Context | None, image: np.ndarray, box: tuple[int, int, int, int],
    readings: list[dict], template: int | None, candidates: set[int],
) -> tuple[int | None, float, str, tuple[int, int, int, int]]:
    """Use colour OCR only to confirm a positive value proposed by a digit template."""
    if not candidates or context is None or _clip_rect(box, image) != box:
        return None, 0.0, "", box
    crops = _read_count_crops(context, image, box, readings, template)
    count = crops[0][0]
    score = min(crop[1] for crop in crops)
    if (count not in candidates or score < .90
            or any(value != count or raw != str(count) for value, _, raw in crops)):
        return None, 0.0, "", box
    return count, score, str(count), box


def _cell_boxes(
    roi: tuple[int, int, int, int], columns: int, rows: int
) -> list[tuple[int, int, int, int, int, int]]:
    roi_x, roi_y, roi_width, roi_height = roi
    boxes: list[tuple[int, int, int, int, int, int]] = []
    for row in range(rows):
        y1 = roi_y + round(row * roi_height / rows)
        y2 = roi_y + round((row + 1) * roi_height / rows)
        for column in range(columns):
            x1 = roi_x + round(column * roi_width / columns)
            x2 = roi_x + round((column + 1) * roi_width / columns)
            boxes.append((x1, y1, x2 - x1, y2 - y1, row, column))
    return boxes


def _fixed_layout_cells(
    roi: tuple[int, int, int, int], grid: tuple[int, int]
) -> list[LayoutCell]:
    columns, rows = grid
    return [
        LayoutCell(
            slot=slot,
            row=row,
            column=column,
            box=(x, y, width, height),
            center=(x + width / 2.0, y + height / 2.0),
        )
        for slot, (x, y, width, height, row, column) in enumerate(
            _cell_boxes(roi, columns, rows)
        )
    ]


def _auto_circle_radius_range(index: AgentIndex, params: dict) -> tuple[int, int]:
    configured = params.get("auto_circle_radius")
    if configured is not None:
        if not isinstance(configured, (list, tuple)) or len(configured) != 2:
            raise ValueError("auto_circle_radius 必须为 [最小半径, 最大半径]")
        min_radius, max_radius = (int(configured[0]), int(configured[1]))
        if min_radius <= 0 or max_radius < min_radius:
            raise ValueError("auto_circle_radius 的半径范围无效")
        return min_radius, max_radius

    template_widths = [int(templates.shape[2]) for _, templates in index.variants]
    return (
        max(8, int(round(min(template_widths) * 0.60))),
        max(10, int(round(max(template_widths) * 0.98))),
    )


def _cluster_circles(
    circles: list[tuple[float, float, float]],
    axis: int,
    tolerance: float,
) -> list[list[tuple[float, float, float]]]:
    groups: list[list[tuple[float, float, float]]] = []
    for circle in sorted(circles, key=lambda item: item[axis]):
        if not groups:
            groups.append([circle])
            continue
        center = sum(item[axis] for item in groups[-1]) / len(groups[-1])
        if abs(circle[axis] - center) <= tolerance:
            groups[-1].append(circle)
        else:
            groups.append([circle])
    return groups


def _minimum_bag_row_pitch(
    complete_row_centers: list[float], column_spacing: float, row_tolerance: float,
) -> float | None:
    if len(complete_row_centers) < 3:
        return None
    distances = np.diff(complete_row_centers)
    pitch = float(np.median(distances))
    if not column_spacing * .65 <= pitch <= column_spacing * 1.6:
        return None
    if any(abs(distance - pitch) > row_tolerance for distance in distances):
        return None
    return float(np.min(distances))


def detect_auto_layout(
    image: np.ndarray,
    index: AgentIndex,
    roi: tuple[int, int, int, int],
    grid_hint: tuple[int | None, int | None],
    params: dict,
    *,
    fixed_columns: tuple[float, ...] | None = None,
) -> tuple[list[LayoutCell], dict]:
    roi_x, roi_y, roi_width, roi_height = roi
    crop = _crop(image, roi)
    gray = cv2.medianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 5)
    min_radius, max_radius = _auto_circle_radius_range(index, params)
    min_distance = float(params.get("auto_circle_min_distance", min_radius * 1.7))
    accumulator_threshold = float(params.get("auto_circle_threshold", 35))
    detected = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_distance,
        param1=80,
        param2=accumulator_threshold,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if detected is None:
        return [], {
            "reason": "auto-layout-no-circles",
            "circle_radius": [min_radius, max_radius],
        }

    circles = [
        (float(x + roi_x), float(y + roi_y), float(radius))
        for x, y, radius in detected[0]
        if x - radius >= 0
        and y - radius >= 0
        and x + radius < roi_width
        and y + radius < roi_height
    ]
    if not circles:
        return [], {
            "reason": "auto-layout-no-complete-circles",
            "circle_radius": [min_radius, max_radius],
        }

    discarded = []
    if fixed_columns is not None:
        spacing = min(np.diff(fixed_columns))
        on_grid = []
        for circle in circles:
            if min(abs(circle[0] - x) for x in fixed_columns) <= spacing / 4:
                on_grid.append(circle)
            else:
                discarded.append(circle)
        if not on_grid:
            return [], {"reason": "auto-layout-no-circles-in-fixed-columns"}
        circles = on_grid

    median_radius = float(np.median([circle[2] for circle in circles]))
    row_tolerance = float(
        params.get("auto_row_tolerance", max(12.0, median_radius * 0.55))
    )
    column_tolerance = float(
        params.get("auto_column_tolerance", max(12.0, median_radius * 0.75))
    )
    rows = _cluster_circles(circles, axis=1, tolerance=row_tolerance)
    row_centers = [sum(item[1] for item in group) / len(group) for group in rows]
    if fixed_columns is not None:
        complete_row_centers = [
            center for row, center in zip(rows, row_centers)
            if len(row) == len(fixed_columns)
            and all(sum(abs(circle[0] - x) <= spacing / 4 for circle in row) == 1 for x in fixed_columns)
        ]
        pitch = _minimum_bag_row_pitch(complete_row_centers, spacing, row_tolerance)

        def between_rows(y: float) -> bool:
            if pitch is None:
                return False
            first, last = complete_row_centers[0], complete_row_centers[-1]
            # Use the nearest plausible clipped row at each edge. Measuring
            # from the local edge avoids accumulating center jitter across rows.
            if y < first:
                adjacent = first - pitch
                return (adjacent - median_radius < roi_y
                        and adjacent + row_tolerance < y < first - row_tolerance)
            if y > last:
                adjacent = last + pitch
                return (adjacent + median_radius >= roi_y + roi_height
                        and last + row_tolerance < y < adjacent - row_tolerance)
            return all(abs(y - center) > row_tolerance for center in complete_row_centers)

        retained_rows = []
        retained_centers = []
        discarded_between_rows = []
        for row, center in zip(rows, row_centers):
            if len(row) == 1 and between_rows(center):
                discarded_between_rows.extend(row)
            else:
                retained_rows.append(row)
                retained_centers.append(center)
        if discarded_between_rows:
            rows, row_centers = retained_rows, retained_centers
            circles = [circle for row in rows for circle in row]
        if discarded and (len(rows) < 2 or len(rows) != len(complete_row_centers)
                or not all(spacing * .65 <= pitch <= spacing * 1.6 for pitch in np.diff(row_centers))
                or any(not row_centers[0] - spacing / 2 <= y <= row_centers[-1] + spacing / 2
                       and not between_rows(y)
                       for _, y, _ in discarded)):
            return [], {"reason": "auto-layout-ambiguous-after-filtering-off-grid-circles",
                        "discarded_centers": [circle[:2] for circle in discarded]}
        discarded.extend(discarded_between_rows)
    columns = _cluster_circles(circles, axis=0, tolerance=column_tolerance)
    column_centers = [sum(item[0] for item in group) / len(group) for group in columns]

    columns_hint, rows_hint = grid_hint
    if columns_hint is not None and len(columns) > columns_hint:
        raise ValueError(
            f"auto 模式检测到 {len(columns)} 列，超过 grid 提示的 {columns_hint} 列"
        )
    if rows_hint is not None and len(rows) > rows_hint:
        raise ValueError(
            f"auto 模式检测到 {len(rows)} 行，超过 grid 提示的 {rows_hint} 行"
        )

    slot_columns = columns_hint or len(columns)
    cells: list[LayoutCell] = []
    for row, group in enumerate(rows):
        for center_x, center_y, radius in sorted(group, key=lambda item: item[0]):
            column = int(
                np.argmin([abs(center_x - anchor) for anchor in column_centers])
            )
            diameter = max(1, int(round(radius * 2)))
            cells.append(
                LayoutCell(
                    slot=row * slot_columns + column,
                    row=row,
                    column=column,
                    box=(
                        int(round(center_x - radius)),
                        int(round(center_y - radius)),
                        diameter,
                        diameter,
                    ),
                    center=(center_x, center_y),
                )
            )
    cells.sort(key=lambda cell: (cell.row, cell.column))
    detail = {
        "circle_radius": [min_radius, max_radius],
        "detected_count": len(cells),
        "inferred_grid": [len(columns), len(rows)],
        "row_centers": [round(value, 2) for value in row_centers],
        "column_centers": [round(value, 2) for value in column_centers],
        "centers": [
            [round(cell.center[0], 2), round(cell.center[1], 2)] for cell in cells
        ],
    }
    if discarded:
        detail["discarded_centers"] = [circle[:2] for circle in discarded]
    return cells, detail


def recognize_item_grid(
    image: np.ndarray,
    index: AgentIndex,
    roi: tuple[int, int, int, int],
    grid: tuple[int, int],
    params: dict,
    context: Context | None,
    layout_cells: list[LayoutCell] | None = None,
    *, review_dispatch: bool = False,
) -> tuple[list[dict], list[dict]]:
    min_roi_bottom_distance = float(params.get("count_min_roi_bottom_distance", 0))
    if not math.isfinite(min_roi_bottom_distance) or min_roi_bottom_distance < 0:
        raise ValueError("count_min_roi_bottom_distance 必须是非负有限数")
    roi_bottom = roi[1] + roi[3]
    if review_dispatch and "count_binary_fallback_thresholds" not in params:
        params = dict(params, count_binary_fallback_thresholds=(*DEFAULT_COUNT_FALLBACKS, DISPATCH_SOFT_THRESHOLD))
    recognized: list[dict] = []
    rejected: list[dict] = []
    cells = layout_cells if layout_cells is not None else _fixed_layout_cells(roi, grid)
    for cell in cells:
        slot, row, column = cell.slot, cell.row, cell.column
        x, y, width, height = cell.box
        center = cell.center
        matched, diagnostics = recognize_agent_in_cell(image, center, index, params)
        if matched is None:
            rejected.append(
                {
                    "slot": slot,
                    "row": row,
                    "column": column,
                    "cell_box": [x, y, width, height],
                    **diagnostics,
                }
            )
            continue

        count: Optional[int] = None
        count_score = 0.0
        count_raw = ""
        count_box = (0, 0, 0, 0)
        count_readings: list[dict] = []
        recognize_count_enabled = bool(params.get("recognize_count", True))
        if recognize_count_enabled:
            roi_bottom_distance = roi_bottom - matched.item_center[1]
            if roi_bottom_distance < min_roi_bottom_distance:
                rejected.append(
                    {
                        "slot": slot,
                        "row": row,
                        "column": column,
                        "cell_box": [x, y, width, height],
                        "entity_type": matched.entity_type,
                        "item_id": matched.agent_id,
                        "item_name": matched.operator_name,
                        "best_agent_id": matched.agent_id,
                        "operator_id": matched.operator_id,
                        "operator_name": matched.operator_name,
                        "coarse_score": matched.coarse_score,
                        "match_score": matched.match_score,
                        "match_runner_up_agent_id": (matched.match_runner_up_agent_id),
                        "match_runner_up_score": matched.match_runner_up_score,
                        "match_margin": matched.match_margin,
                        "match_scale": matched.match_scale,
                        "refined": matched.refined,
                        "refine_group": matched.refine_group,
                        "refine_score": matched.refine_score,
                        "refine_margin": matched.refine_margin,
                        "match_box": list(matched.match_box),
                        "item_center": list(matched.item_center),
                        "count_box": list(count_box),
                        "count_score": count_score,
                        "count_raw": count_raw,
                        "roi_bottom_distance": roi_bottom_distance,
                        "reason": "count-too-close-to-roi-bottom",
                    }
                )
                continue
            if params.get("count_mode") == "bag_consensus":
                count, count_score, count_raw, count_box = recognize_bag_count(
                    context, image, matched, params, count_readings,
                )
            else:
                count, count_score, count_raw, count_box = recognize_count(
                    context, image, matched.item_center, params, readings=count_readings,
                )
                if review_dispatch and count_readings:
                    candidates = {r["count"] for r in count_readings
                                  if r["count"] is not None and r["count"] > 0}
                    # Keep an unopposed original fallback, especially thin 1s that OCR often misses.
                    supported = count in candidates and any(
                        r["count"] == count
                        and (r["source"] == "primary" or r["threshold"] != DISPATCH_SOFT_THRESHOLD)
                        for r in count_readings
                    )
                    if candidates and (len(candidates) > 1 or not supported):
                        count, count_score, count_raw, count_box = confirm_dispatch_count(
                            context, image, count_box, count_readings, count, candidates,
                        )
            if review_dispatch:
                from custom.reco.bag_digits import read_count

                window = _relative_rect(matched.item_center, (-4, 26, 58, 27), "count_box")
                if _clip_rect(window, image) == window:
                    stroke = read_count(_crop(image, window))
                    if stroke is not None and stroke != count:
                        # 笔画匹配只返回数量，没有可沿用的置信分数。
                        count_readings.append(dict(count=stroke, score=0.0, raw=str(stroke),
                                                   source="stroke", count_box=window))
                        if count is None or count < 1:
                            count, count_score, count_raw, count_box = stroke, 0.0, str(stroke), window
                        else:
                            # 读数冲突时只允许 OCR 确认笔画读数。
                            count, count_score, count_raw, count_box = confirm_dispatch_count(
                                context, image, count_box, count_readings, count, {stroke},
                            )
            min_count = max(0, int(params.get("count_min_value", 1)))
            if bool(params.get("count_required", True)) and (
                count is None or count < min_count
            ):
                rejected.append(
                    {
                        "slot": slot,
                        "row": row,
                        "column": column,
                        "cell_box": [x, y, width, height],
                        "entity_type": matched.entity_type,
                        "item_id": matched.agent_id,
                        "item_name": matched.operator_name,
                        "best_agent_id": matched.agent_id,
                        "operator_id": matched.operator_id,
                        "operator_name": matched.operator_name,
                        "coarse_score": matched.coarse_score,
                        "match_score": matched.match_score,
                        "match_runner_up_agent_id": (matched.match_runner_up_agent_id),
                        "match_runner_up_score": matched.match_runner_up_score,
                        "match_margin": matched.match_margin,
                        "match_scale": matched.match_scale,
                        "refined": matched.refined,
                        "refine_group": matched.refine_group,
                        "refine_score": matched.refine_score,
                        "refine_margin": matched.refine_margin,
                        "match_box": list(matched.match_box),
                        "item_center": list(matched.item_center),
                        "count_box": list(count_box),
                        "count": count,
                        "count_score": count_score,
                        "count_raw": count_raw,
                        "count_readings": count_readings,
                        "reason": "count-not-recognized",
                    }
                )
                continue

        recognized.append(
            {
                "slot": slot,
                "row": row,
                "column": column,
                "entity_type": matched.entity_type,
                "item_id": matched.agent_id,
                "item_name": matched.operator_name,
                "agent_id": matched.agent_id,
                "operator_id": matched.operator_id,
                "operator_name": matched.operator_name,
                "count": count,
                "count_score": count_score,
                "count_raw": count_raw,
                "count_readings": count_readings,
                "coarse_score": matched.coarse_score,
                "match_score": matched.match_score,
                "match_runner_up_agent_id": matched.match_runner_up_agent_id,
                "match_runner_up_score": matched.match_runner_up_score,
                "match_margin": matched.match_margin,
                "match_scale": matched.match_scale,
                "refined": matched.refined,
                "refine_group": matched.refine_group,
                "refine_score": matched.refine_score,
                "refine_margin": matched.refine_margin,
                "cell_box": [x, y, width, height],
                "match_box": list(matched.match_box),
                "item_center": list(matched.item_center),
                "count_box": list(count_box),
            }
        )
    return recognized, rejected


def recognize_item_auto(
    image: np.ndarray,
    index: AgentIndex,
    roi: tuple[int, int, int, int],
    grid_hint: tuple[int | None, int | None],
    params: dict,
    context: Context | None,
) -> tuple[list[dict], list[dict], dict]:
    cells, layout = detect_auto_layout(image, index, roi, grid_hint, params)
    if not cells:
        return [], [layout], layout
    auto_params = auto_recognition_params(params)
    recognized, rejected = recognize_item_grid(
        image,
        index,
        roi,
        (1, 1),
        auto_params,
        context,
        layout_cells=cells,
    )
    return recognized, rejected, layout


def auto_recognition_params(params: dict) -> dict:
    output = dict(params)
    output.setdefault("top_k", 20)
    output.setdefault("feature_y_offsets", [-4, 0, 4])
    output.setdefault("match_search_box", [-45, -43, 90, 86])
    return output


def _record_results(
    path: Path,
    timestamp: str,
    invocation_id: str,
    mode: str,
    index_path: Path,
    results: list[dict],
) -> None:
    if not results:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "timestamp": timestamp,
            "invocation_id": invocation_id,
            "mode": mode,
            "acquisition_channel": result.get("acquisition_channel", ""),
            **result,
            "cell_box": json.dumps(result["cell_box"], ensure_ascii=False),
            "match_box": json.dumps(result["match_box"], ensure_ascii=False),
            "item_center": json.dumps(result["item_center"], ensure_ascii=False),
            "count_box": json.dumps(result["count_box"], ensure_ascii=False),
            "index_path": str(index_path),
        }
        for result in results
    ]

    with _RECORD_LOCK:
        if path.suffix.lower() in {".txt", ".jsonl"}:
            with path.open("a", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            return

        if path.exists() and path.stat().st_size:
            _upgrade_csv_fields(path)
        needs_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if needs_header:
                writer.writeheader()
            writer.writerows(rows)


def _upgrade_csv_fields(path: Path) -> None:
    """Add newly introduced report columns to an existing compatible CSV."""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        existing_fields = reader.fieldnames
        if existing_fields == CSV_FIELDS:
            return
        if not existing_fields:
            raise ValueError(f"报告 CSV 缺少表头: {path}")
        unknown_fields = [field for field in existing_fields if field not in CSV_FIELDS]
        if unknown_fields:
            raise ValueError(f"报告 CSV 含有无法迁移的字段 {unknown_fields}: {path}")
        rows = list(reader)

    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@AgentServer.custom_recognition("AgentItemRecognition")
class AgentItemRecognition(CustomRecognition):
    """Recognize agent-associated items and quantities, then append a log.

    Required custom_recognition_param:
        roi: [x, y, width, height].

    Common optional parameters:
        index_path / npz_path / npx_path:
            Recognition NPZ.  Relative paths are resolved from the repo root.
        record_path / output_path:
            .csv appends CSV rows; .txt/.jsonl appends one JSON object per row.
        layout_mode:
            fixed (default) evenly divides the ROI by ``grid``; auto detects
            the circular item backgrounds and does not require ``grid``.
        grid:
            In fixed mode, 1 or [1, 1] selects single mode and
            [columns, rows] selects batch mode.  In auto mode it may be
            omitted, be an expected column count, or be [columns, rows].
        auto_circle_radius:
            Optional [minimum, maximum] circle radius.  By default it is
            inferred from the loaded template scale.
        top_k: coarse candidates to verify (fixed default 5; auto default 20).
        match_threshold: full-template threshold (default 0.90).
        recognize_count: enable quantity recognition (default true).
        count_required: reject a matched portrait when quantity recognition
            fails (default true).
        count_min_roi_bottom_distance: reject a matched portrait whose center
            is closer than this many pixels to the ROI bottom (default 0).
        count_mode: digit_template (default), ocr, or bag_consensus for bag grid scans.
        digit_index_path: 0-9 glyph NPZ (default agent/agent-item-digit-index.npz).
        count_max_digits: maximum accepted quantity length (default 6).
        count_digit_threshold: per-digit template threshold (default 0.45).
        count_ocr_model/count_ocr_threshold: used only in legacy OCR mode.
        feature_y_offsets: optional vertical offsets for a scrolling grid.
        enable_refine: enable index-defined conditional color refinement
            (default true).
        refine_threshold/refine_min_margin: optionally override the index's
            refinement acceptance thresholds.
        refine_alignment_radius: optional local pixel search around each
            refine member's own full-template alignment (default 0, max 8).

    Pixel boxes below are relative to each grid cell's center and can be
    overridden for another UI layout:
        feature_box: [-24, -27, 48, 44]
        match_search_box: [-41, -38, 82, 71]
        count_box: loaded from the digit index; currently [-35, 20, 95, 44].
        count_tight_box: [25, 26, 27, 24] (legacy OCR mode only).
    """

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult | None:
        try:
            params = json.loads(argv.custom_recognition_param or "{}")
            if not isinstance(params, dict):
                raise ValueError("custom_recognition_param 必须是对象")

            image = argv.image
            roi = _parse_rect(params.get("roi"), "roi")
            clipped_roi = _clip_rect(roi, image)
            if clipped_roi != roi:
                raise ValueError(f"roi 超出截图范围: {roi}, image={image.shape}")
            index_path = _resolve_path(
                params.get(
                    "index_path", params.get("npz_path", params.get("npx_path"))
                ),
                DEFAULT_INDEX_PATH,
            )
            record_path = _resolve_record_path(
                params.get("record_path", params.get("output_path"))
            )
            index = _load_index(index_path)
            layout_mode = str(params.get("layout_mode", "fixed")).strip().lower()
            layout_detail: dict = {}
            if layout_mode == "auto":
                grid_hint = _parse_auto_grid_hint(params.get("grid"))
                results, rejected, layout_detail = recognize_item_auto(
                    image, index, roi, grid_hint, params, context
                )
                grid: tuple[int, int] | None = None
                grid_log: Any = grid_hint
                mode = "auto"
            elif layout_mode == "fixed":
                grid = _parse_grid(params.get("grid", 1))
                results, rejected = recognize_item_grid(
                    image, index, roi, grid, params, context
                )
                grid_log = grid
                mode = "single" if grid == (1, 1) else "batch"
            else:
                raise ValueError("layout_mode 必须为 fixed 或 auto")
            if not results:
                logger.info(
                    f"【火眼金睛麻圆酱】未识别到有效条目，layout={layout_mode}, "
                    f"roi={roi}, grid={grid_log}, "
                    f"rejected={rejected}"
                )
                return None

            timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
            invocation_id = uuid.uuid4().hex
            _record_results(
                record_path,
                timestamp,
                invocation_id,
                mode,
                index_path,
                results,
            )

            detail = {
                "timestamp": timestamp,
                "invocation_id": invocation_id,
                "mode": mode,
                "layout_mode": layout_mode,
                "roi": list(roi),
                "grid": list(grid) if grid is not None else params.get("grid"),
                "layout": layout_detail,
                "index_path": str(index_path),
                "record_path": str(record_path),
                "results": results,
                "rejected": rejected,
            }
            logger.info(
                f"【火眼金睛麻圆酱】识别到 {len(results)} 个条目，"
                f"已记录至 {record_path}"
            )
            return CustomRecognition.AnalyzeResult(
                box=roi,
                detail=json.dumps(detail, ensure_ascii=False),
            )
        except Exception as exc:
            logger.exception(f"角色物品识别失败: {exc}")
            return None
