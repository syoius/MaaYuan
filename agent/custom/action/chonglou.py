"""杳杳重楼行可选 Agent。仅在选著录和酎金市两个入口运行。"""
import re
import time
from dataclasses import dataclass, replace

import cv2
from zhconv import convert
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.pipeline import JOCR
from utils import logger

TAGS = ("参伐临斩", "流光坠野", "习风祈雨", "候气成律")
COLORS = {"金": (6, 22), "紫": (110, 131), "蓝": (89, 107)}
TRANSLATE = str.maketrans("參叄臨斬墜習風氣購買確銅斧獲賣罄藍個價餘額錄", "参参临斩坠习风气购买确铜斧获卖罄蓝个价余额录")
SHOP = "重楼事件-购物测试"
CONFIG = "重楼Agent-著录配置"


@dataclass(frozen=True)
class Card:
    tags: tuple
    x: int
    y: int
    color: str = ""
    page: int = 0
    free: bool = False
    title: str = ""

    def same_item(self, other):
        # 售罄后商品会重排，页码和列号只用于当次点击。
        return self.title == other.title and (not self.color or not other.color or self.color == other.color)


@dataclass(frozen=True)
class Word:
    text: str
    x: int
    y: int


def describe_card(card):
    color = card.color or "颜色未识别"
    labels = "+".join(card.tags) or "词条未识别"
    return f"「{card.title or '名称未识别'}」-{color}-{labels}"


def priority(settings):
    slots = [settings.get(f"slot{i}", tag) for i, tag in enumerate(TAGS, 1)]
    # 保留首次出现的优先级，旧配置的空值或重复项不会漏掉任何一种著录。
    return tuple(dict.fromkeys(tag for tag in (*slots, *TAGS) if tag in TAGS))


def ranked(cards, order, colors="", names=None):
    """同分时保留扫描顺序。"""
    names = names or ()

    def key(card):
        rank = min((order.index(t) for t in card.tags if t in order), default=len(order))
        color = colors.index(card.color) if card.color and card.color in colors else len(colors)
        preferred_dual = len(card.tags) >= 2 and bool(order and order[0] in card.tags)
        name_rank = names.index(card.title) if card.title in names else len(names)
        return (name_rank, not preferred_dual, rank, color)

    valid = [c for c in cards if (c.title in names
             or len(c.tags) >= 2 or any(t in order for t in c.tags))]
    return sorted(valid, key=key)


def choose(cards, order, colors="", names=None):
    return next(iter(ranked(cards, order, colors, names)), None)


def tags(words):
    # 同一个标签可能分成两段 OCR，不能把两段当作双词条。
    found = []
    for w in words:
        for tag in TAGS:
            if (tag in w.text or w.text in (tag[:2], tag[2:])) and tag not in found:
                found.append(tag)
    return tuple(found)


def choices(words, titles=(), names=(), image=None):
    # 两张或三张卡间距约 230px，同一卡的两行标签按横坐标合并。
    groups = []
    for word in sorted(words, key=lambda w: w.x):
        if not tags([word]):
            continue
        if not groups or word.x - groups[-1][0].x > 100:
            groups.append([])
        groups[-1].append(word)
    cards = []
    unused_titles = list(titles)
    for group in groups:
        label = min(group, key=lambda word: word.y)
        title = min((w for w in unused_titles if abs(w.x-label.x) < 90),
                    key=lambda w: (w.text not in names, abs(w.y-510), abs(w.x-label.x)), default=None)
        if title:
            unused_titles.remove(title)
        color = color_at(image, title.x, title.y) if image is not None and title else ""
        cards.append(Card(tags(group), label.x, label.y, color, title=title.text if title else ""))
    cards.extend(Card((), w.x, w.y+100, title=w.text)
                 for w in unused_titles if w.text in names)
    return cards


def color_at(image, x, y):
    # 与原 Pipeline 使用相同的 HSV 范围，取著录标题色带，避开白字。
    hsv = cv2.cvtColor(image[y-13:y+13, x-62:x+62], cv2.COLOR_BGR2HSV)
    hits = [name for name, (lo, hi) in COLORS.items()
            if cv2.countNonZero(cv2.inRange(hsv, (lo, 48, 83), (hi, 235, 255))) >= 360]
    return hits[0] if len(hits) == 1 else ""


def unavailable(text):
    return "售罄" in text or "已拥有" in text.replace("擁", "拥")


def shop_title(word, top, bottom):
    return (top <= word.y <= bottom and re.fullmatch(r"[\u3400-\u9fff]{2,8}", word.text)
            and not tags([word]) and not unavailable(word.text))


def shop_cards(image, words, page, names=(), read_title=None):
    cards = []
    title_top, title_bottom = (610, 684) if page else (529, 595)
    for x in (139, 361, 583):
        col = [w for w in words if abs(w.x - x) < 94]
        titles = [w for w in col if shop_title(w, title_top, title_bottom)]
        if not titles and read_title and tags(w for w in col if title_top+38 <= w.y <= title_bottom+88):
            # 整片 OCR 漏掉卡名时，只补扫这张卡的标题色带。
            nominal_y = 633 if page else 575
            if not any(unavailable(w.text) and abs(w.y-nominal_y) <= 85 for w in col):
                roi = (x-69, title_top, 138, title_bottom-title_top+1)
                titles = [w for w in read_title(roi) if shop_title(w, title_top, title_bottom)]
        if not titles:
            continue
        title = min(titles, key=lambda w: (w.text not in names, abs(w.y-(633 if page else 575))))
        y = title.y
        if any(unavailable(w.text) for w in col if y-95 <= w.y <= y+112):
            continue
        labels = tags(w for w in col if y+26 <= w.y <= y+112)
        color = color_at(image, x, y)
        free = any(w.text in ("0", "20") and abs(w.y-y-169) <= 27 for w in col)
        cards.append(Card(labels, x, y, color, page, free, title.text))
    return cards


class Session:
    def __init__(self, context):
        self.ctx = context
        self.controller = context.tasker.controller
        config = context.get_node_data(CONFIG)["attach"]
        self.order = priority(config)
        self.names = None
        if config.get("custom_priority_enabled"):
            self.names = tuple(dict.fromkeys(convert(config.get("preferred_names", ""), "zh-cn").split()))
        self.colors = config.get("colors", "金紫蓝")
        if sorted(self.colors) != sorted(COLORS):
            raise ValueError("购物顺序必须包含金、紫、蓝各一次")

    def check(self):
        if self.ctx.tasker.stopping:
            raise InterruptedError

    def screen(self):
        self.check()
        image = self.controller.post_screencap().wait().get()
        if image is None or image.shape[:2] != (1280, 720):
            raise ValueError("重楼 Agent 需要 720×1280 的标准截图")
        return image

    def ocr(self, image, roi, minimum=0.75):
        detail = self.ctx.run_recognition_direct("OCR", JOCR(roi=roi), image)
        words = []
        for item in (detail.all_results if detail else []) or []:
            if item.score < minimum:
                continue
            x, y, w, h = item.box
            text = convert(re.sub(r"\s+", "", item.text).translate(TRANSLATE), "zh-cn")
            words.append(Word(text, x+w//2, y+h//2))
        return words

    def match(self, name, image):
        detail = self.ctx.run_recognition(name, image)
        return detail if detail and detail.hit else None

    def click(self, x, y, *, post_delay=0.5):
        # 与原 Pipeline 的默认点击前等待一致。
        time.sleep(0.5)
        self.check()
        if not self.controller.post_click(x, y).wait().status.succeeded:
            raise RuntimeError("点击失败")
        time.sleep(post_delay)

    def select(self):
        # Agent 省去了原来的检查节点，给卡片入场动画留出时间。
        time.sleep(0.5)
        candidates = []
        for _ in range(3):
            image = self.screen()
            if not self.match("重楼事件-选择著录", image):
                time.sleep(0.4)
                continue
            labels = self.ocr(image, (20, 697, 680, 125))
            titles = self.ocr(image, (20, 465, 680, 100))
            candidates = choices(labels, titles, self.names or (), image)
            card = choose(candidates, self.order, "金紫蓝", self.names)
            if card:
                logger.info("重楼·著录候选  " + " / ".join(describe_card(c) for c in candidates))
                self.click(card.x, card.y-100)
                logger.info(f"重楼·选择著录  {describe_card(card)}")
                # 确认和后续流程仍由著录-确认选择负责。
                return True
            time.sleep(0.4)
        logger.info("重楼·选择著录  未匹配到词条，尝试确认当前著录")
        return True

    def read_shop(self):
        for _ in range(6):
            im = self.screen()
            if self.dismiss(im):
                continue
            if self.match(SHOP, im):
                return im
            time.sleep(0.35)
        raise RuntimeError("未能恢复酎金市列表")

    def move(self, page):
        self.read_shop()
        start, end = (870, 540) if page else (540, 870)
        time.sleep(0.5)
        self.check()
        if not self.controller.post_swipe(640, start, 640, end, 600).wait().status.succeeded:
            raise RuntimeError("商店滑动失败")
        time.sleep(0.8)
        return self.read_shop()

    def row(self, image, page):
        words = self.ocr(image, (22, 365, 675, 510))
        cards = shop_cards(image, words, page, self.names or (), lambda roi: self.ocr(image, roi))
        for i, card in enumerate(cards):
            if card.free:
                continue
            # 单独的 0 容易被整块 OCR 漏掉，只对免费标记做一次局部补读。
            roi = (card.x-30, card.y+142, 95, 56)
            if any(w.text in ("0", "20") for w in self.ocr(image, roi, 0.55)):
                cards[i] = replace(card, free=True)
        return cards

    def act(self, name, hit):
        self.check()
        result = self.ctx.run_action(name, hit.box)
        if not result or not result.success:
            logger.warning(f"重楼·弹窗动作未完成，重新识别「{name}」")
            time.sleep(0.4)

    def dismiss(self, image):
        # CustomAction 内只执行命中的动作，然后回到原操作，不运行该节点的 next。
        for name in ("重楼-获得购买奖励", "重楼事件-激活著录强化", "重楼事件-空白处关闭"):
            hit = self.match(name, image)
            if hit:
                self.act(name, hit)
                return True
        return False

    def button(self, image, roi, text):
        matches = [word for word in self.ocr(image, roi) if word.text == text]
        return matches[0] if len(matches) == 1 else None

    def purchase(self, card):
        # 左侧外框直接进入确认，避开词条说明和卡面详情。
        self.click(card.x-90, card.y-25, post_delay=1.5)
        outcome = "skip"
        purchase_attempts = 0
        confirm_attempts = 0
        shortage_attempts = 0
        for _ in range(14):
            im = self.screen()
            lack = self.match("重楼事件-铜斧刃不足", im)
            if lack:
                if shortage_attempts >= 3:
                    return "exit", None
                shortage_attempts += 1
                outcome = "short"
                self.act("重楼事件-铜斧刃不足", lack)
            elif self.match("重楼-确认购买-2", im):
                if outcome != "short":
                    words = self.ocr(im, (70, 475, 580, 220))
                    message = "".join(w.text for w in sorted(words, key=lambda w: (w.y//25, w.x)))
                    if valid_confirmation(message, card):
                        button = self.button(im, (412, 678, 222, 183), "确定")
                        if not button:
                            time.sleep(0.35)
                            continue
                        if confirm_attempts >= 3:
                            return "exit", None
                        self.click(button.x, button.y, post_delay=2.0)
                        confirm_attempts += 1
                        outcome = "bought"
                    else:
                        outcome = "skip"
                        self.cancel(im)
                else:
                    time.sleep(0.35)
            elif self.match("重楼-确认购买金", im):
                # 如果进入了卡面详情，先处理购买按钮，避免误点下方的空白处关闭。
                if not confirm_attempts and outcome != "short":
                    info = self.ocr(im, (50, 205, 620, 730))
                    if (any(w.text == card.title for w in info)
                            and not any(unavailable(w.text) for w in info)):
                        button = self.button(im, (303, 939, 114, 63), "购买")
                        if not button:
                            time.sleep(0.35)
                            continue
                        if purchase_attempts >= 3:
                            return "exit", None
                        self.click(button.x, button.y, post_delay=2.0)
                        purchase_attempts += 1
                        outcome = "bought"
                    else:
                        self.dismiss(im)
                else:
                    time.sleep(0.35)
            elif self.dismiss(im):
                continue
            elif self.match(SHOP, im):
                return outcome, im
            else:
                time.sleep(0.35)
        return "exit", None

    def cancel(self, image):
        for w in self.ocr(image, (65, 650, 290, 355)):
            if w.text == "取消":
                self.click(w.x, w.y)
                return
        time.sleep(0.35)

    def shop(self):
        # 计划和购买记录只在这次进店期间存在，退出或异常均不会带到下一家。
        top = self.row(self.move(0), 0)
        page = 1
        visible = self.row(self.move(page), page)
        cards = top + visible
        logger.info("重楼·商店候选  " + (" / ".join(describe_card(c) for c in cards) or "未识别到商品"))
        history = []
        blocked = set()
        free = any(c.free for c in cards)
        if free:
            plan = sorted((c for c in cards if c.free and c.title in (self.names or ())),
                          key=lambda c: self.names.index(c.title))
        else:
            plan = ranked(cards, self.order, self.colors, self.names)
        seen = cards.copy()
        skipped = []
        for _ in range(6):
            if not free:
                plan = [c for c in plan if c.color not in blocked]
                if not plan:
                    break
            target = plan.pop(0) if plan else None
            for attempt in range(2):
                if attempt:
                    page = 1-page
                    visible = self.row(self.move(page), page)
                if free and target is None:
                    card = next((c for c in visible if c.free and not any(
                        c.same_item(old) for old in history + skipped)), None)
                else:
                    card = next((c for c in visible if c.same_item(target)), None)
                if card:
                    break
            if not card:
                if target is None:
                    break
                continue
            result, shop_image = self.purchase(card)
            if result == "exit":
                return False
            if result == "bought":
                history.append(card)
                logger.info(f"重楼·商店已购买  {describe_card(card)}")
            elif result == "short" and not free:
                logger.info(f"重楼·商店铜斧刃不足，跳过  {describe_card(card)}")
                # 铜斧刃不足时，跳过同色和更贵的颜色。颜色未知时只跳过当前商品。
                if card.color:
                    blocked.update("蓝紫金"["蓝紫金".index(card.color):])
            else:
                skipped.append(card)
            visible = self.row(shop_image, page)
            if not free:
                newly_visible = [c for c in visible if not c.free and not any(c.same_item(old) for old in seen)]
                if newly_visible:
                    seen.extend(newly_visible)
                    plan = ranked(plan + newly_visible, self.order, self.colors, self.names)
                    logger.info("重楼·商店补识别  " + " / ".join(describe_card(c) for c in newly_visible))
        return True


def valid_confirmation(text, card):
    text = text.translate(TRANSLATE)
    if not (card.title and card.title in text and "购买" in text and "铜斧刃" in text):
        return False
    return not card.free or bool(re.search(r"(?<![0-9])(?:0|20)个?铜斧刃", text))



@AgentServer.custom_action("ChonglouRecords")
class ChonglouRecords(CustomAction):
    def run(self, context, argv):
        try:
            session = Session(context)
            if argv.node_name == "重楼Agent-选著录":
                ok = session.select()
            elif argv.node_name == "重楼Agent-购著录":
                ok = session.shop()
            else:
                ok = False
            if not ok:
                logger.warning(f"重楼 Agent 未能确认当前页面，交回原流程「{argv.node_name}」")
            return CustomAction.RunResult(success=ok)
        except InterruptedError:
            return CustomAction.RunResult(success=False)
        except Exception:
            logger.exception("重楼 Agent 已停止当前操作")
            return CustomAction.RunResult(success=False)
