"""Read claimed game achievements and generate a local YuanHub backup."""
from __future__ import annotations

import json
from http.client import HTTPException
import re
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from urllib import error, parse, request
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median
from uuid import uuid4

import cv2
from loguru import logger
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.tasker import TaskerEventSink
from zhconv import convert

from custom.action.inventory_reporting import (
    ACCOUNT_PATH, AUTH_NODE_NAME, AUTO_UPLOAD_MODE, DEFAULT_BASE_URL, UploadSettings,
    _parse_bound_account, resolve_token,
)
from utils.remote_file_sync import create_https_context

ROOT = Path(__file__).resolve().parents[3] / "debug" / "achievement-scan"
GAMES = {"dhy": "代号鸢", "ry": "如鸢"}
SECTIONS = ("金兰之义", "恋念缠绵", "绣衣天下", "日理万机", "刀光剑影")
RATIO = re.compile(r"(\d+)\s*[/／]\s*(\d+)")
DIGITS = re.compile(r"\d+")
ORDINAL = re.compile(r"(?:[·・．.第–—-])\s*([零〇一二两三四五六七八九十百千0-9]+)$")
MAX_SAFE_INTEGER = 2**53 - 1


def simplified_text(value):
    return convert(unicodedata.normalize("NFKC", value), "zh-cn")


def normalize(value):
    text = simplified_text(value).casefold()
    return "".join(char for char in text if char.isalnum())


def similarity(left, right):
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def match_key(value):
    # Limit substitutions to a known OCR confusion in this flower name.
    return re.sub("茶[靡蘼藦]|荼[靡藦]", "荼蘼", normalize(value))


class CatalogMatcher:
    def __init__(self, catalog):
        self.rows = [(entry, match_key(entry[0]), match_key(entry[1])) for entry in catalog]
        self.names = Counter(name for _, name, _ in self.rows)
        self.rules = Counter(rule for _, _, rule in self.rows)

    def match(self, title, condition):
        title_key, condition_key = match_key(title), match_key(condition)
        if not condition_key:
            return None
        ordinal = ORDINAL.search(simplified_text(title))
        numbers = DIGITS.findall(condition_key)
        candidates = []
        for entry, name, rule in self.rows:
            if not rule or DIGITS.findall(rule) != numbers:
                continue
            # An exact hit in one field cannot overrule conflicting evidence in the other.
            if self.names[title_key] and title_key and title_key != name:
                continue
            if self.rules[condition_key] and condition_key != rule:
                continue
            candidate_ordinal = ORDINAL.search(simplified_text(entry[0]))
            if ordinal and (not candidate_ordinal or ordinal[1] != candidate_ordinal[1]):
                continue
            if title_key and DIGITS.findall(title_key) != DIGITS.findall(name):
                continue
            rule_score = similarity(condition_key, rule)
            if rule == condition_key and self.rules[rule] == 1:
                return entry
            if not title_key or not name:
                candidates.append((rule_score, entry))
                continue
            score = 0.4 * similarity(title_key, name) + 0.6 * rule_score
            candidates.append((score, entry))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates:
            return None
        score, entry = candidates[0]
        threshold = 0.90 if title_key and match_key(entry[0]) else 0.95
        if score + 1e-9 < threshold or (len(candidates) > 1 and score - candidates[1][0] + 1e-9 < 0.08):
            return None
        return entry


@dataclass(frozen=True)
class Line:
    text: str
    y: float


def aligned_shift(before, after):
    """Estimate signed scroll displacement using independent, unique OCR lines."""
    before_counts = Counter(normalize(line.text) for line in before)
    after_counts = Counter(normalize(line.text) for line in after)
    previous = {normalize(line.text): line.y for line in before}
    offsets = [
        line.y - previous[key]
        for line in after
        if len(key := normalize(line.text)) >= 3
        and before_counts[key] == after_counts[key] == 1
    ]
    for estimate in sorted(offsets, key=lambda point: sum(abs(point - other) <= 9 for other in offsets), reverse=True):
        agreeing = [offset for offset in offsets if abs(offset - estimate) <= 9]
        if len(agreeing) >= 2 and len(agreeing) * 2 >= len(offsets):
            return median(agreeing)
    return None


def result_items(detail):
    if not detail or not detail.hit:
        return ()
    return detail.filtered_results or ((detail.best_result,) if detail.best_result else ())


def box_center(box):
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def ocr_lines(context, image, *, retry=False):
    node = "成就扫描-补读成就文字" if retry else "成就扫描-识别列表文字"
    detail = context.run_recognition(node, image)
    groups = []
    # The wider retry area captures long progress values; exclude reward labels.
    for y, x, text in sorted((*box_center(item.box)[::-1], item.text)
                              for item in result_items(detail) if item.box[0] < 517):
        if groups and abs(groups[-1][0] - y) <= 12:
            groups[-1][1].append((x, text))
        else:
            groups.append((y, [(x, text)]))
    return [Line(" ".join(text for _, text in sorted(words)), y) for y, words in groups]


def read_card(lines, stamp_y):
    heading = next(
        (line for line in reversed(lines) if 28 <= stamp_y - line.y <= 77 and RATIO.search(line.text)), None
    )
    if heading is None:
        nearby = [line for line in lines if abs(stamp_y - line.y - 51) <= 14]
        if not nearby:
            # A symbol-only heading may be omitted entirely by OCR.
            detail = [line.text for line in lines if -27 <= line.y - stamp_y <= 32]
            return "", "".join(detail), None, None, detail
        heading = min(nearby, key=lambda line: abs(stamp_y - line.y - 51))
    ratio = RATIO.search(heading.text)
    title = (heading.text[:ratio.start()] if ratio else heading.text).strip()
    condition = []
    for line in lines:
        if heading.y + 13 < line.y < heading.y + 86:
            if RATIO.search(line.text):
                break
            condition.append(line.text)
    current, target = (int(ratio[1]), int(ratio[2])) if ratio else (None, None)
    return title, "".join(condition), current, target, [heading.text, *condition]


def write_json(path, document):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        except BaseException:
            stream.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


STATES = {"pending": "尚未扫描", "partial": "部分完成", "failed": "扫描失败", "complete": "扫描完成"}


LOG_LABELS = {"completed": "已领取", "incomplete": "未完成"}


def gold_border(image, heading_y):
    # At 720x1280 the border sits 32px above and 95px below the title.
    # Require two horizontal edges or one edge and the card's red dot.
    y = round(heading_y)

    def edge(center):
        strip = image[max(343, center - 8):min(1025, center + 9), 245:625]
        if not strip.size:
            return False
        mask = cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV), (10, 85, 170), (35, 255, 255))
        return bool((mask > 0).mean(axis=1).max() >= 0.55)

    top, bottom = edge(y - 32), edge(y + 95)
    if top == bottom:
        return top
    dot = image[y - 30:y + 1, 651:690]
    hsv = cv2.cvtColor(dot, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 110, 160), (12, 255, 255))
    return cv2.countNonZero(red) >= 24


def hidden_row(title, condition):
    return "达成成就后解锁" in normalize(condition) or "??" in unicodedata.normalize("NFKC", title)


def hidden_offsets(lines):
    return [line.y for line in lines if hidden_row(line.text, line.text) and RATIO.search(line.text)]


def hidden_shift(before, after):
    # Repeated locked rows lack unique OCR anchors. Estimate travel only
    # within their overlap, never using this estimate to claim an achievement.
    a, b = hidden_offsets(before), hidden_offsets(after)
    if not a or not b or max(len(a), len(b)) < 2:
        return None
    offsets = [y - x for x in a for y in b if -MAX_SHIFT <= y - x <= -ROW_PITCH]
    return min(offsets, key=lambda dy: abs(dy + TARGET_SHIFT), default=None)


def logged_cards(section):
    # Gold frames are recognized for navigation only.
    return (card for card in section["cards"] if card.get("status") in LOG_LABELS)


def section_summary(name, section):
    cards = list(logged_cards(section))
    statuses = {c["achievement_id"]: c["status"] for c in cards if c.get("achievement_id")}
    counts = Counter(statuses.values())
    totals = "，".join(f"{label} {counts[key]} 个" for key, label in LOG_LABELS.items())
    reviews = sum("review" in c for c in cards)
    return f"{name}：{STATES[section['state']]}，{totals}，待手动核对 {reviews} 个"


SCAN_MODES = {"completed": "只扫描已完成", "all": "全部扫描"}


class ScanRun:
    def __init__(self, game, scope="全部", mode="completed"):
        if mode not in SCAN_MODES:
            raise ValueError("未知的成就扫描内容")
        self.mode = mode
        self.sync_enabled = False
        self.sync_unavailable = False
        self.sync_results = {}
        self.review_revisions = {}
        self.sync_account = None
        if scope not in ("全部", *SECTIONS):
            raise ValueError("未知的成就扫描范围")
        self.scope = scope
        self.game = GAMES[game]
        self.catalog, self.catalog_source = refresh_catalog(game)
        self.game_root = ROOT / game
        self.started_at = datetime.now(timezone.utc)
        run_name = self.started_at.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
        self.output = self.game_root / run_name
        self.output.mkdir(parents=True)
        selected = SECTIONS if scope == "全部" else (scope,)
        self.sections = {section: {"state": "pending", "cards": []} for section in selected}

    def report(self):
        logger.info("========== 成就扫描结果 ==========")
        ids = set()
        reviews = []
        for name, section in self.sections.items():
            logger.info(section_summary(name, section))
            for card in logged_cards(section):
                if card.get("achievement_id"):
                    ids.add(card["achievement_id"])
                elif "review" in card:
                    reviews.append((name, card))
        logger.info(f"累计匹配成功 {len(ids)} 个，待手动核对 {len(reviews)} 个")
        if reviews:
            logger.warning("========== 待手动核对 ==========")
            for index, (name, card) in enumerate(reviews, 1):
                condition = card.get("condition") or "条件未识别"
                logger.warning(f"{index}. 【{name}】{card['review']} · {condition}")
        logger.info(f"成就导入文件：{self.output / 'achievements.json'}")

    def save(self):
        records = {}
        conflicts = set()
        # YuanHub imports pending as a real status. Omit the entire ID even
        # if another observation of the same card had a different status.
        gold = {card.get("achievement_id") for section in self.sections.values()
                for card in section["cards"] if card.get("status") == "pending"}
        for section in self.sections.values():
            for card in section["cards"]:
                achievement_id = card.get("achievement_id")
                if not achievement_id or achievement_id in gold:
                    continue
                progress = card.get("import_progress")
                previous = records.get(achievement_id)
                if previous and previous.get("progress") != progress:
                    conflicts.add(achievement_id)
                record = {"achievement_id": achievement_id, "status": card["status"]}
                if progress is not None:
                    record["progress"] = progress
                records[achievement_id] = record
        for achievement_id in conflicts:
            records[achievement_id].pop("progress", None)
        write_json(self.output / "achievements.json", {
            "format": "yuanhub-achievement",
            "schema_version": 1,
            "game": self.game,
            "catalog_version": self.catalog["version"],
            "exported_at": self.started_at.isoformat(),
            "source_account": {"name": "MaaYuan 成就扫描"},
            "records": list(records.values()),
        })
        return records


EDGE_TOLERANCE = 15
EDGE_CONFIRMATIONS = 3
ROW_PITCH = 143.4
TARGET_SHIFT = round(2 * ROW_PITCH)
MAX_SHIFT = round(2.5 * ROW_PITCH)


def next_step(step, shift):
    # Adjust by observed travel, including inertia. Ignore short end-of-list bounces.
    if shift > -50:
        return step
    correction = max(-30, min(24, round((TARGET_SHIFT + shift) * 0.4)))
    return max(120, min(245, step + correction))


def gap_start(lines, delta):
    # On 720x1280 frames the heading centre is ~40px below the gap.
    # Project multiple rows onto the same gap to reject partial OCR boxes.
    pitch = ROW_PITCH
    middle = 682 - delta / 2
    headings = [line.y for line in lines if 360 <= line.y <= 1006 and RATIO.search(line.text)]
    candidates = []
    for y in headings:
        estimates = []
        for other in headings:
            offset = round((other - y) / pitch)
            projected = other - offset * pitch
            if abs(projected - y) <= 6:
                estimates.append(projected - 40)
        if len(estimates) < 2 or len(estimates) * 2 <= len(headings):
            continue
        gap = median(estimates)
        start = round(gap + round((middle - gap) / pitch) * pitch)
        if 380 <= start <= 980 and 380 <= start + delta <= 980:
            candidates.append((-len(estimates), abs(start - middle), start))
    return min(candidates)[2] if candidates else None


class UnsafeScreen(Exception):
    """Stop all input when the list cannot be verified."""


class SectionScanner:
    def __init__(self, context, session, index):
        self.context = context
        self.controller = context.tasker.controller
        self.session = session
        self.name = SECTIONS[index - 1]
        self.result = session.sections[self.name]
        self.catalog = session.catalog["sections"][self.name]
        self.matcher = CatalogMatcher(self.catalog)
        self.mode = getattr(session, "mode", "completed")
        self.prior_cards = list(self.result["cards"])
        self.observed = {}
        self.logged_ids = {c["achievement_id"] for c in logged_cards(self.result) if c.get("achievement_id")}
        self.position = 0.0
        self.latest_lines = ()
        self.top_confirmed = False

    def retry_unresolved(self, frame):
        # Read again after a short drag within the list.
        unresolved = [position for position, card in self.observed.items() if not card.get("achievement_id")]
        visible = [position + self.position for position in unresolved if 425 <= position + self.position <= 980]
        if not visible:
            return frame
        delta = 62 if median(visible) < 670 else -62
        self.swipe(delta)
        adjusted, shift = self.capture_overlap(frame)
        if shift is None or abs(shift) > 150:
            raise ValueError("补读后的列表位置未确认")
        if abs(shift) > 5:
            self.position += shift
        self.collect(adjusted)
        return adjusted

    def capture(self, *, retry=False):
        for attempt in range(3):
            if self.context.tasker.stopping:
                raise InterruptedError("扫描已停止")
            image = self.controller.post_screencap().wait().get()
            if image is None or image.shape[:2] != (1280, 720):
                raise UnsafeScreen("成就扫描需要 720×1280 的框架截图")
            panel = self.context.run_recognition(f"成就扫描-确认{self.name}", image)
            if not panel or not panel.hit:
                raise UnsafeScreen("当前板块消失或被弹窗遮挡")
            lines = ocr_lines(self.context, image, retry=retry or attempt > 0)
            if len(lines) >= 2:
                self.latest_lines = lines
                return image, lines
        raise ValueError("列表 OCR 锚点不足")

    def swipe(self, delta, duration=750, *, settle=0.45):
        if self.context.tasker.stopping:
            raise InterruptedError("扫描已停止")
        if not 30 <= abs(delta) <= 370:
            raise UnsafeScreen("滑动范围异常")
        start = gap_start(self.latest_lines, delta)
        for _ in range(2):
            if start is not None:
                break
            self.capture(retry=True)
            start = gap_start(self.latest_lines, delta)
        if start is None:
            raise UnsafeScreen("无法定位成就卡片间隙")
        self.latest_lines = ()
        if self.context.tasker.stopping:
            raise InterruptedError("扫描已停止")
        job = self.controller.post_swipe(365, start, 365, start + delta, duration).wait()
        if not job.succeeded:
            raise UnsafeScreen("列表滑动失败")
        time.sleep(settle)

    def capture_overlap(self, frame):
        # Retry a missed OCR match in place before moving the list again.
        for _ in range(2):
            current = self.capture()
            shift = aligned_shift(frame[1], current[1])
            if shift is not None:
                break
        return current, shift

    def stamp_centers(self, image):
        detail = self.context.run_recognition("成就扫描-匹配绣衣章", image)
        visited = []
        for stamp in sorted(result_items(detail), key=lambda item: item.score, reverse=True):
            _, y = box_center(stamp.box)
            if any(abs(y - seen) < 55 for seen in visited):
                continue
            visited.append(y)
        return sorted(visited)

    def card_rows(self, image, lines):
        stamps = self.stamp_centers(image)
        rows = [(y, "completed") for y in stamps if 416 <= y <= 997]
        if self.mode != "completed":
            for line in lines:
                ratio = RATIO.search(line.text)
                y = line.y + 51
                if not 416 <= y <= 997 or any(abs(y - cy) < 50 for cy in stamps):
                    continue
                if not ratio and not gold_border(image, line.y):
                    continue
                title, condition, current, target, _ = read_card(lines, y)
                if hidden_row(title, condition) or any(abs(y - cy) < 50 for cy, _ in rows):
                    continue
                # A full counter alone proves neither a claim nor a gold frame.
                status = None
                if gold_border(image, line.y):
                    if current is None or (current == target and target):
                        status = "pending"
                elif current is not None and current < target:
                    status = "incomplete"
                rows.append((y, status))
        return sorted(rows, key=lambda item: item[0])

    def verify_duplicate(self, y, entry, condition, status):
        # Each vote must come from a new capture of the same row and status.
        previous = (entry[2], normalize(condition))
        for _ in range(2):
            image, lines = self.capture(retry=True)
            nearby = [cy for cy, state in self.card_rows(image, lines) if state == status and abs(cy - y) <= 25]
            if len(nearby) != 1:
                continue
            title, rule, current, target, _ = read_card(lines, nearby[0])
            candidate = self.matcher.match(title, rule)
            if not candidate or (current is not None and current > target):
                continue
            vote = (candidate[2], normalize(rule))
            if vote == previous and candidate[2] == entry[2]:
                return True
            previous = vote
        return False

    def collect(self, frame):
        image, lines = frame
        needs_retry = False
        for y, status in self.card_rows(image, lines):
            # Completed cards can be cut off by the sticky header or footer.
            # The overlapping frame will include the entirety of this card.
            if not 416 <= y <= 997:
                continue
            title, condition, current, target, raw = read_card(lines, y)
            existing = self.observed.get(self.observation_key(y))
            if existing and existing.get("achievement_id"):
                continue
            entry = self.matcher.match(title, condition) if status and (current is None or current <= target) else None
            if entry and self.matcher.names[match_key(entry[0])] > 1:
                if not self.verify_duplicate(y, entry, condition, status):
                    entry = None
            if entry is None:
                previous = self.observation_key(y)
                needs_retry |= previous not in self.observed
            self.remember(y, title, condition, current, target, raw, entry, status)
        return needs_retry

    def observation_key(self, y):
        position = y - self.position
        return next((key for key in self.observed if abs(key - position) < 42), position)

    def collect_with_retry(self, frame):
        needs_retry = self.collect(frame)
        if not needs_retry:
            return frame
        retry = self.capture(retry=True)
        shift = aligned_shift(frame[1], retry[1])
        if shift is not None and abs(shift) <= 5:
            self.collect(retry)
        return self.retry_unresolved(frame)

    def remember(self, y, title, condition, current, target, raw, entry, status="completed"):
        key = self.observation_key(y)
        existing = self.observed.get(key)
        if existing and (existing.get("achievement_id") or not entry and len(existing["raw_ocr"]) >= len(raw)):
            return
        card = {
            "title": title, "condition": condition, "current": current, "target": target,
            "status": status, "stamp_confirmed": status == "completed", "raw_ocr": raw,
        }
        if entry:
            name, _, achievement_id, catalog_target = entry
            card["catalog_name"] = name
            card["achievement_id"] = achievement_id
            if current is not None and catalog_target == target and 0 <= current <= min(target, MAX_SAFE_INTEGER):
                card["import_progress"] = current
        else:
            card["review"] = f"疑似 {title}，待手动核对" if title else "名称未识别，待手动核对"
        self.observed[key] = card
        self.sync_cards()
        self.session.save()
        if entry and status in LOG_LABELS and achievement_id not in self.logged_ids:
            self.logged_ids.add(achievement_id)
            suffix = f" · {entry[1]}" if self.matcher.names[match_key(name)] > 1 else ""
            logger.info(f"{self.name}[{len(self.logged_ids)}]识别{LOG_LABELS[status]}成就「{name}」{suffix}")

    def go_to_top(self):
        frame = self.capture()
        unchanged = 0
        for _ in range(430):
            self.swipe(370, duration=650)
            next_frame = self.capture()
            shift = aligned_shift(frame[1], next_frame[1])
            unchanged = unchanged + 1 if shift is not None and abs(shift) <= EDGE_TOLERANCE else 0
            if unchanged >= EDGE_CONFIRMATIONS:
                return next_frame
            frame = next_frame
        raise ValueError("未确认列表顶部")

    def seek_stamps(self, frame):
        # Stamped cards form the last contiguous block. No overlap is needed
        # until we locate its leading edge, even if a fast swipe skips a screen.
        moved = False
        unchanged = 0
        for step in range(430):
            stamps = self.stamp_centers(frame[0])
            if stamps:
                break
            if unchanged >= EDGE_CONFIRMATIONS:
                if not moved:
                    raise UnsafeScreen("滑动后列表未移动，无法确认到底")
                logger.info(f"{self.name}：已到底，未发现绣衣章")
                return None, moved
            self.swipe(-370, duration=410, settle=0.5)
            current = self.capture()
            shift = aligned_shift(frame[1], current[1])
            if shift is not None and abs(shift) <= EDGE_TOLERANCE:
                unchanged += 1
            else:
                unchanged = 0
                if shift is None:
                    # A fast seek can advance beyond all visible OCR anchors.
                    before = {normalize(line.text) for line in frame[1]}
                    after = {normalize(line.text) for line in current[1]}
                    moved |= len(before - after) >= 2 and len(after - before) >= 2
                else:
                    moved |= shift < -EDGE_TOLERANCE
            frame = current
        else:
            raise ValueError("未能定位绣衣章或列表底部")

        if step == 0:
            return frame, False
        moved = True  # A previously unstamped screen has changed to a stamped one.
        unchanged = 0
        for attempt in range(430):
            # A preceding heading one row above the first seal establishes
            # the boundary. Back up also when the top row is clipped.
            if not stamps or any(RATIO.search(line.text) and 165 <= stamps[0] - line.y <= 225
                                 for line in frame[1]):
                return frame, moved
            if attempt == 0:
                logger.info(f"{self.name}：顶部已有绣衣章或首行不完整，回滑查找第一张盖章卡")
            self.swipe(185, duration=620)
            previous = self.capture()
            shift = aligned_shift(frame[1], previous[1])
            unchanged = unchanged + 1 if shift is not None and abs(shift) <= EDGE_TOLERANCE else 0
            frame = previous
            if unchanged >= EDGE_CONFIRMATIONS:
                return frame, moved
            stamps = self.stamp_centers(frame[0])
        raise ValueError("未确认盖章区域起点")

    def scan(self):
        logger.info(f"{self.name}：回到列表顶部")
        frame = self.go_to_top()
        self.top_confirmed = True
        if self.mode != "completed":
            moved_down = False
            logger.info(f"{self.name}：从顶部开始，{SCAN_MODES[self.mode]}")
        else:
            logger.info(f"{self.name}：快速下滑寻找绣衣章")
            frame, moved_down = self.seek_stamps(frame)
            if frame is None:
                return
            logger.info(f"{self.name}：已定位盖章区域，每次向下约两张，逐条核对成就")
        unchanged = 0
        frame = self.collect_with_retry(frame)
        step_size = 200
        for _ in range(1200):
            self.swipe(-step_size, duration=680, settle=0.4)
            next_frame, shift = self.capture_overlap(frame)
            recovered = False
            if self.mode != "completed" and shift is None:
                shift = hidden_shift(frame[1], next_frame[1])
            if shift is None or not -MAX_SHIFT <= shift <= EDGE_TOLERANCE:
                logger.warning(f"{self.name}：翻页重叠未确认，短距离回退补扫")
                for distance in (85, 65, 45):
                    self.swipe(-distance if shift is not None and shift > EDGE_TOLERANCE else distance)
                    next_frame = self.capture()
                    shift = aligned_shift(frame[1], next_frame[1])
                    if shift is not None and -MAX_SHIFT <= shift <= EDGE_TOLERANCE:
                        recovered = True
                        step_size = max(135, step_size - 35)
                        break
                if not recovered:
                    raise ValueError("当前位置补扫后仍无法确认翻页重叠")
            if abs(shift) <= EDGE_TOLERANCE:
                unchanged = 0 if recovered else unchanged + 1
                if unchanged >= EDGE_CONFIRMATIONS:
                    if not moved_down:
                        raise UnsafeScreen("滑动后列表未移动，无法确认到底")
                    logger.info(f"{self.name}：已确认到底")
                    return
            else:
                unchanged = 0
                moved_down = True
                if not recovered:
                    step_size = next_step(step_size, shift)
                self.position += shift
            if unchanged == 0:
                next_frame = self.collect_with_retry(next_frame)
            else:
                self.collect(next_frame)
            frame = next_frame
        raise ValueError("未确认列表底部")

    def sync_cards(self):
        cards = {}
        for card in [*self.prior_cards, *self.observed.values()]:
            key = card.get("achievement_id") or (
                normalize(card["title"]), normalize(card["condition"]),
                card["current"], card["target"], id(card) if not card["title"] else None,
            )
            cards[key] = card
        self.result["cards"] = list(cards.values())

    def run(self):
        self.result["state"] = "partial"
        try:
            self.scan()
            self.result["state"] = "complete"
        finally:
            self.sync_cards()


def yuanhub_opener():
    return request.build_opener(request.HTTPSHandler(context=create_https_context()), NoSyncRedirect())


class ScanBindingError(Exception):
    pass


CATALOG_DIR = Path(__file__).resolve().parents[2]


def validate_catalog(catalog, game):
    if catalog.get("game") != game:
        raise ScanBindingError("图鉴游戏不匹配")
    version = catalog.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ScanBindingError("图鉴缺少版本")
    seen = set()
    for name in SECTIONS:
        rows = catalog["sections"].get(name)
        if not isinstance(rows, list) or not rows:
            raise ScanBindingError("图鉴缺少板块：" + name)
        for row in rows:
            if not isinstance(row, list) or len(row) != 4:
                raise ScanBindingError("成就条目格式错误")
            title, rule, key, target = row
            if (not all(isinstance(v, str) and v.strip() for v in (key, title, rule))
                    or key in seen or (target is not None and (type(target) is not int or target < 0))):
                raise ScanBindingError("成就编号重复或图鉴条目无效")
            seen.add(key)
    return catalog


def catalog_for_scan(data, game):
    categories = {row["category_id"]: row["name"] for row in data["categories"]}
    sections = {name: [] for name in SECTIONS}
    for row in data["entries"]:
        section = categories[row["category_id"]]
        if row.get("game", game) != game:
            raise ScanBindingError("成就所属游戏不匹配")
        if section in sections:
            sections[section].append([row["name"], row["condition"], row["achievement_id"], row.get("target")])
    return validate_catalog({"game": data["game"], "version": data["catalog_version"], "sections": sections}, game)


def refresh_catalog(code):
    game = GAMES[code]
    cache = CATALOG_DIR / f"achievements.{code}.remote.json"
    builtin = CATALOG_DIR / f"achievements.{code}.json"
    def read_valid(path):
        try:
            return validate_catalog(json.loads(path.read_bytes()), game)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ScanBindingError):
            return None

    previous = read_valid(cache)
    try:
        latest = fetch_catalog(game, previous)
    except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError, ScanBindingError) as exc:
        logger.warning(f"YuanHub 成就图鉴刷新失败（{_sync_reason(exc)}）")
        catalog = previous or read_valid(builtin)
        if catalog is None:
            raise ScanBindingError("没有可用的成就图鉴") from None
        source = "上次同步的图鉴" if previous else "内置图鉴"
        logger.warning(f"使用{source}，可能缺少新成就")
        return catalog, source
    if latest != previous:
        try:
            write_json(cache, latest)
        except OSError:
            logger.warning("图鉴缓存写入失败，本次仍使用 YuanHub 最新图鉴")
        return latest, "已从 YuanHub 更新"
    return latest, "已与 YuanHub 核对，图鉴为最新"


def fetch_catalog(game, previous=None):
    headers = {"Accept": "application/json"}
    etag = previous.get("etag") if previous else None
    if isinstance(etag, str) and re.fullmatch(r'(?:W/)?"[a-fA-F0-9]{64}"', etag):
        headers["If-None-Match"] = etag
    req = request.Request(
        DEFAULT_BASE_URL + "/open-api/achievements/scan-catalog?" + parse.urlencode({"game": game}),
        headers=headers,
    )
    try:
        with yuanhub_opener().open(req, timeout=15) as response:
            catalog = catalog_for_scan(json.load(response), game)
            if response.headers.get("ETag"):
                catalog["etag"] = response.headers["ETag"]
            return catalog
    except error.HTTPError as exc:
        if exc.code == 304 and "If-None-Match" in headers:
            exc.close()
            return previous
        reason = {410: "图鉴接口暂不可用（HTTP 410）", 429: "请求过于频繁，请稍后再试"}
        raise ScanBindingError(reason.get(exc.code, f"HTTP {exc.code}")) from None


def scan_settings(context):
    node = context.get_node_data(AUTH_NODE_NAME) or {}
    token = resolve_token(str((node.get("attach") or {}).get("token") or "").strip())
    if not token:
        raise ScanBindingError("请填写百宝箱 YuanHub 连接码")
    return UploadSettings(AUTO_UPLOAD_MODE, token, DEFAULT_BASE_URL)


def scan_binding(game, settings):
    if not settings or settings.base_url != DEFAULT_BASE_URL:
        raise ScanBindingError("缺少有效连接配置")
    req = request.Request(DEFAULT_BASE_URL + ACCOUNT_PATH, headers={"Authorization": "Bearer " + settings.token})
    with yuanhub_opener().open(req, timeout=8) as response:
        body = response.read().decode("utf-8")
    account = _parse_bound_account(body)
    bound_game = json.loads(body)["data"].get("game")
    if bound_game and bound_game != game:
        raise ScanBindingError("绑定账号与所选游戏不一致")
    return settings, account


def _sync_reason(exc):
    if isinstance(exc, ScanBindingError):
        return str(exc)
    if isinstance(exc, error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, PermissionError):
        return "无权读取连接配置"
    if isinstance(exc, (error.URLError, TimeoutError, ConnectionError)):
        return "无法连接或超时"
    if isinstance(exc, (KeyError, ValueError, TypeError)):
        return "连接信息或响应格式错误"
    if isinstance(exc, FileNotFoundError):
        return "找不到所需文件"
    if isinstance(exc, OSError):
        code = getattr(exc, "winerror", None) or exc.errno
        return f"系统错误 {code}" if code is not None else "系统读写失败"
    return type(exc).__name__


class NoSyncRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def send_scan(settings, account_id, game, records, *, review_revisions=None):
    body = {"account_id": account_id, "game": game, "records": list(records.values())}
    req = request.Request(
        settings.base_url + "/open-api/achievements/sync",
        json.dumps(body, ensure_ascii=False).encode("utf-8"),
        {"Authorization": "Bearer " + settings.token, "Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    if settings.base_url != DEFAULT_BASE_URL:
        raise ValueError("同步地址不匹配")
    opener = yuanhub_opener()
    with opener.open(req, timeout=30) as response:
        result = json.loads(response.read())["data"]
    updated, unchanged, conflicts = result["updated"], result["unchanged"], result["conflicts"]
    if (result.get("account_id") != account_id or type(updated) is not int or type(unchanged) is not int
            or min(updated, unchanged) < 0 or not isinstance(conflicts, dict)
            or not conflicts.keys() <= records.keys() or updated + unchanged + len(conflicts) != len(records)):
        raise ValueError("同步回执不匹配")
    versions = result.get("review_revisions")
    if review_revisions is not None and isinstance(versions, dict):
        for key, rev in versions.items():
            if (conflicts.get(key) in ("completed", "abandoned") and type(rev) is int and rev >= 0
                    and records[key]["status"] == "incomplete"):
                review_revisions[key] = rev
    return updated, unchanged, conflicts


def sync_section(context, session, name, saved):
    if not session.sync_enabled or session.sync_unavailable or name in session.sync_results or context.tasker.stopping:
        return
    cards = session.sections[name]["cards"]
    # Also guard against gold frames if supplied a previously saved batch.
    gold = {c.get("achievement_id") for c in cards if c.get("status") == "pending"}
    records = {
        key: saved[key] for card in cards
        if (key := card.get("achievement_id")) in saved and key not in gold
        and saved[key]["status"] in ("completed", "incomplete")
    }
    if not records:
        session.sync_results[name] = (0, 0, {})
        logger.info(f"{name}：没有需要同步的成就，已保留本地结果")
        return
    # Reserve this batch before sending. A lost response must not cause a
    # second submission from a repeated pipeline node or the finish action.
    session.sync_results[name] = None
    step = "查询绑定账号"
    try:
        settings, account = scan_binding(session.game, session.sync_config)
        binding = (settings.base_url, account.id)
        if session.sync_account is None:
            session.sync_account = binding
        elif session.sync_account != binding:
            logger.warning(f"{name}：绑定账号或服务地址已改变，跳过同步，已保留本地结果")
            return
        if context.tasker.stopping:
            return
        step = "同步成就"
        updated, unchanged, conflicts = send_scan(
            settings, account.id, session.game, records, review_revisions=session.review_revisions,
        )
    except error.HTTPError as exc:
        if exc.code in (404, 410) and step == "同步成就":
            session.sync_unavailable = True
            logger.warning(f"YuanHub 成就同步接口不可用（HTTP {exc.code}），后续板块仅保存扫描结果")
            return
        message = {
            401: "连接码无效", 403: "请在 YuanHub 补齐 MaaYuan 成就同步权限",
            404: "服务端尚未提供成就同步或账号不存在", 409: "云端档案已变化，请重新同步",
            422: "请核对绑定账号、所选游戏和扫描数据",
        }.get(exc.code, "服务暂不可用")
        logger.warning(f"{name}：{step}失败（HTTP {exc.code}），{message}，已保留本地结果")
        return
    except Exception as exc:
        reason = _sync_reason(exc)
        logger.warning(f"{name}：{step}失败（{reason}），本地结果已保留")
        return
    session.sync_results[name] = (updated, unchanged, conflicts)
    logger.info(f"{name}：YuanHub 已同步，更新 {updated} 个，未变化 {unchanged} 个，待核对 {len(conflicts)} 个")


def report_sync(session):
    updated = unchanged = 0
    conflicts = {}
    missing = []
    for name, section in session.sections.items():
        result = session.sync_results.get(name)
        if result is None:
            if any(card.get("achievement_id") and card.get("status") in ("completed", "incomplete") for card in section["cards"]):
                missing.append(name)
            continue
        changed, same, issues = result
        updated += changed
        unchanged += same
        conflicts.update(issues)
    logger.info(f"YuanHub 同步汇总：更新 {updated} 个，未变化 {unchanged} 个，待核对 {len(conflicts)} 个")
    if missing:
        logger.warning(f"未提交或未确认同步的板块：{'、'.join(missing)}，请核对本地结果")
    if conflicts:
        labels = {"completed": "已完成", "abandoned": "已放弃", "pending": "未核对", "incomplete": "未完成",
                  "unknown": "当前图鉴无此编号", "invalid_progress": "进度与图鉴不符", "progress_regression": "云端进度更高"}
        logger.warning("========== 同步待核对（暂时保留原状态） ==========")
        candidates = {}
        for section, data in session.sections.items():
            for card in logged_cards(data):
                key = card.get("achievement_id")
                if key in conflicts:
                    reason = labels.get(conflicts[key], "状态冲突")
                    name = card.get("catalog_name") or card["title"]
                    logger.warning(f"【{section}】「{name}」{card['condition']} · YuanHub：{reason}，游戏：{LOG_LABELS[card['status']]}")

                    if (card["status"] == "incomplete" and conflicts[key] in ("completed", "abandoned")
                            and key in session.review_revisions):
                        candidates[key] = dict(section=section, name=name, state=reason, condition=card["condition"])
        if candidates:
            review_changes(session, candidates, conflicts)


def review_changes(session, candidates, conflicts):
    from custom.action.achievement_review import choose_changes

    logger.info(f"请核对 {len(candidates)} 项成就，关闭窗口将保留原状态")
    try:
        selected = choose_changes(list(candidates.values()))
    except Exception:
        logger.warning("无法打开成就核对窗口，已保留原状态")
        return
    if not selected:
        logger.info("未选择更改，已保留原状态")
        return
    keys = list(candidates)
    records = {}
    for index in selected:
        key = keys[index]
        records[key] = dict(achievement_id=key, status="incomplete", review_status=conflicts[key],
                            review_revision=session.review_revisions[key])
    try:
        settings, account = scan_binding(session.game, session.sync_config)
        if (settings.base_url, account.id) != session.sync_account:
            logger.warning("连接配置已变化，未提交核对结果")
            return
        updated, _, skipped = send_scan(settings, account.id, session.game, records)
    except Exception:
        logger.warning("无法确认核对结果，请在 YuanHub 查看当前状态，不会自动重试")
        return
    logger.info(f"YuanHub 核对完成，改为未完成 {updated} 项，未勾选 {len(keys) - len(records)} 项")
    for key in skipped:
        item = candidates[key]
        logger.warning(f"【{item['section']}】「{item['name']}」档案已变化，已跳过")


@AgentServer.custom_action("AchievementScan")
class AchievementScan(CustomAction):
    sessions = {}

    @classmethod
    def finalize(cls, task_id):
        session = cls.sessions.pop(task_id, None)
        if session is not None:
            try:
                session.save()
            finally:
                session.report()
                if session.sync_enabled:
                    report_sync(session)

    def run(self, context, argv):
        params = json.loads(argv.custom_action_param)
        phase = params["phase"]
        task_id = argv.task_detail.task_id
        try:
            if phase == "start":
                config = context.get_node_data("成就扫描-选择范围")
                scope = config["attach"]["scope"]
                options = context.get_node_data("成就扫描-识别列表文字") or {}
                settings = options.get("attach", {})
                mode = settings.get("scan_mode", "all" if settings.get("all_states") else "completed")
                if mode == "unclaimed":  # Legacy saved selection
                    mode = "all"
                try:
                    session = ScanRun(params["game"], scope, mode)
                except Exception as exc:
                    logger.error(f"YuanHub 成就图鉴读取失败（{_sync_reason(exc)}），已停止扫描")
                    return False
                count = sum(len(rows) for rows in session.catalog["sections"].values())
                logger.info(f"《{session.game}》成就图鉴：{session.catalog_source}，共 {count} 条")
                sync_node = context.get_node_data("成就扫描-匹配绣衣章") or {}
                target = sync_node.get("attach", {}).get("sync_yuanhub")
                enabled = target == "connection"
                credentials = None
                binding = None
                if enabled:
                    step = "读取连接配置"
                    try:
                        credentials = scan_settings(context)
                        step = "查询绑定账号"
                        upload, account = scan_binding(GAMES[params["game"]], credentials)
                        binding = (upload.base_url, account.id)
                    except Exception as exc:
                        enabled = False
                        logger.warning(f"YuanHub：{step}失败（{_sync_reason(exc)}），本次仅保存扫描结果")
                    else:
                        logger.info(f"YuanHub：已确认绑定账号「{account.name}」")
                session.sync_enabled = enabled
                session.sync_config = credentials
                session.sync_account = binding
                logger.info(f"成就扫描范围：{scope}，{SCAN_MODES[mode]}")
                session.save()
                self.sessions[task_id] = session
                return True
            if phase == "finish":
                self.finalize(task_id)
                return True
            session = self.sessions.get(task_id)
            if session is None:
                logger.warning("成就扫描会话已结束，停止重复调用")
                return False
            index = params["section"]
            name = SECTIONS[index - 1]
            section = session.sections[name]
            if phase == "skip":
                if section["state"] == "pending":
                    section.update(state="failed", error="板块导航未确认")
            else:
                for _ in range(2):
                    scanner = SectionScanner(context, session, index)
                    try:
                        scanner.run()
                        section.pop("error", None)
                        break
                    except UnsafeScreen as error:
                        section.update(state="partial" if section["cards"] else "failed", error=str(error))
                        logger.error(f"{name}：{error}，已停止扫描，不再点击或切换板块")
                        self.finalize(task_id)
                        return False
                    except InterruptedError:
                        raise
                    except (ValueError, OSError, RuntimeError) as error:
                        section.update(state="partial" if section["cards"] else "failed", error=str(error))
                        logger.warning(f"{name}：{error}")
                        if scanner.top_confirmed:
                            break
            saved = session.save()
            logger.info(section_summary(name, section))
            if phase == "scan" and section["state"] in ("complete", "partial"):
                sync_section(context, session, name, saved)
            return True
        except InterruptedError:
            logger.info("成就扫描已手动停止")
        except Exception:
            logger.exception("成就扫描异常，停止操作并汇总已有记录")
        self.finalize(task_id)
        return False


@AgentServer.tasker_sink()
class AchievementTaskSink(TaskerEventSink):
    def on_raw_notification(self, tasker, msg, details):
        # A stop between pipeline nodes bypasses the custom finish action.
        if msg in ("Tasker.Task.Failed", "Tasker.Task.Succeeded"):
            AchievementScan.finalize(details.get("task_id"))
