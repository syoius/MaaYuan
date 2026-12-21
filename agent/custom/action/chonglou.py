"""杳杳重楼行可选 Agent。仅在选著录和酎金市两个入口运行。"""
import re
import time
from dataclasses import dataclass, replace
from html import escape

import cv2
from zhconv import convert
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.pipeline import JOCR
from utils import get_logger_backend, logger

# 后续适配以 MaaFramework 的 720×1280 原始截图为准，坐标原点在左上角。
# ROI 写成 (左, 上, 宽, 高)。量出左上和右下两点后，用右减左、下减上得到宽和高。
# 先调能覆盖整排的标题和词条 ROI，再校准列中心、相对偏移和按钮。弹窗用各自的截图量。
TAGS = ("参伐临斩", "流光坠野", "习风祈雨", "候气成律")
TRANSLATE = str.maketrans("參叄臨斬墜習風氣購買確銅斧獲賣罄藍個價餘額錄", "参参临斩坠习风气购买确铜斧获卖罄蓝个价余额录")
DEFAULT_COLOR_ORDER = "金紫蓝"
COLOR_COST_ORDER = "蓝紫金"
COLORS = {"金": (6, 22), "紫": (110, 131), "蓝": (89, 107)}  # OpenCV HSV 色相区间
COLOR_BAND_HALF_SIZE = (62, 13)  # 从卡名中心向左右各取 62px，向上下各取 13px
COLOR_MIN_PIXELS = 360
LOG_TEXT_COLORS = {"金": "#BA7E1D", "紫": "#9255BF", "蓝": "#3B79C7"}
CURRENCY = "铜斧刃"
FREE_AMOUNTS = ("0", "20")
PAID_AMOUNTS = {"1500", "600", "300"}

# 普通著录选择
SELECT_LABEL_ROI = (20, 697, 680, 125)  # 框住所有卡片的词条，检查两卡和三卡都覆盖
SELECT_TITLE_ROI = (20, 465, 680, 100)  # 框住整排卡名，避开页标题和卡片描述
SELECT_TITLE_CENTER_Y = 510  # 卡名的典型中心 Y
SELECT_LABEL_GROUP_GAP = 100  # 同一卡词条的最大横向间距，应小于相邻卡的间距
SELECT_TITLE_MATCH_RADIUS = 90  # 卡名与词条能归为同卡的最大横向距离
SELECT_CLICK_OFFSET_Y = -100  # 相对词条中心向上 100px，点到卡面

# 商店两排识别
SHOP_LIST_ROI = (22, 365, 675, 510)  # 一块区域覆盖滑到顶部或底部时要读的那一排
SHOP_COLUMN_CENTERS = (139, 361, 583)  # 从左到右量每一列卡片的中心 X
SHOP_COLUMN_RADIUS = 94  # 每列文字离中心 X 的最大距离
SHOP_TITLE_BANDS = ((529, 595), (610, 684))  # 上、下排各自卡名中心允许的 Y 范围
SHOP_TITLE_CENTERS_Y = (575, 633)  # 上、下排卡名的典型中心 Y
SHOP_TITLE_RETRY_HALF_WIDTH = 69  # 漏读卡名时，以列中心为准左右各补扫 69px
SHOP_TITLE_RETRY_LABEL_OFFSETS = (38, 88)  # 卡名范围上下边界各加相应偏移后找词条
SHOP_TITLE_RETRY_STATUS_RADIUS = 85  # 卡名典型中心上下检查售罄、已拥有的距离
SHOP_STATUS_OFFSETS = (-95, 112)  # 相对实际卡名 Y 的状态文字范围
SHOP_LABEL_OFFSETS = (26, 112)  # 相对实际卡名 Y 的词条范围
SHOP_PRICE_OFFSET_Y = 169  # 从卡名中心到价格栏中心的纵向距离，仅用于零元购
SHOP_PRICE_TOLERANCE_Y = 27  # 零元购文字中心允许偏离价格栏中心的距离
SHOP_FREE_ROI_OFFSETS = ((-65, 142, 140, 56), (-55, 135, 128, 70))  # 两个覆盖完整价格的复核框
SHOP_CLICK_OFFSET = (-90, -25)  # 以列中心 X 和卡名 Y 为基准，点卡片左侧购买外框
# 元组为 (起点 X, 起点 Y, 终点 X, 终点 Y, 毫秒)，依次用于滑到顶部、滑到底部。
SHOP_SWIPES = ((640, 540, 640, 870, 600), (640, 870, 640, 540, 600))

# 购买弹窗
DETAILS_ROI = (50, 205, 620, 730)  # 商品详情的卡名和售卖状态
PURCHASE_BUTTON_ROI = (303, 939, 114, 63)
CONFIRM_MESSAGE_ROI = (70, 475, 580, 220)  # 二次确认框正文，覆盖商品名和货币字样
CONFIRM_BUTTON_ROI = (412, 678, 222, 183)
CANCEL_BUTTON_ROI = (65, 650, 290, 355)
SHOP_TAG_POPUP_ROI = (75, 505, 540, 80)  # 误点词条后出现的说明标题
SHOP_TAG_DISMISS_POINT = (63, 174)  # 词条说明窗外的空白处

# Pipeline 节点
CONFIG = "重楼Agent-著录配置"
SELECT_ACTION = "重楼Agent-选著录"
SHOP_ACTION = "重楼Agent-购著录"
SELECT_PAGE = "重楼事件-选择著录"
SHOP = "重楼事件-购物测试"
SHORTAGE = "重楼事件-铜斧刃不足"
PURCHASE = "重楼-确认购买金"
CONFIRM_PURCHASE = "重楼-确认购买-2"
POPUPS = ("重楼-获得购买奖励", "重楼事件-激活著录强化", "重楼事件-空白处关闭")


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


def describe_card(card, *, rich=False, names=(), order=()):
    title = f"「{card.title or '名称未识别'}」"
    labels = card.tags or ("词条未识别",)
    if not rich:
        return title + "-" + "+".join(labels)
    best_tag = None if card.title in names else next((tag for tag in order if tag in card.tags), None)
    title = escape(title)
    if card.title in names:
        title = f"<strong>{title}</strong>"
    labels_html = "+".join(f"<strong>{escape(tag)}</strong>" if tag == best_tag else escape(tag)
                           for tag in labels)
    content = f"{title}-{labels_html}"
    color = LOG_TEXT_COLORS.get(card.color)
    return f'<span style="color: {color};">{content}</span>' if color else content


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
        name_rank = names.index(card.title) if card.title in names else len(names)
        return (name_rank, rank, len(card.tags) < 2, color)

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
        if not groups or word.x - groups[-1][0].x > SELECT_LABEL_GROUP_GAP:
            groups.append([])
        groups[-1].append(word)
    cards = []
    unused_titles = list(titles)
    for group in groups:
        label = min(group, key=lambda word: word.y)
        title = min((w for w in unused_titles if abs(w.x-label.x) < SELECT_TITLE_MATCH_RADIUS),
                    key=lambda w: (w.text not in names, abs(w.y-SELECT_TITLE_CENTER_Y), abs(w.x-label.x)), default=None)
        if title:
            unused_titles.remove(title)
        color = color_at(image, title.x, title.y) if image is not None and title else ""
        cards.append(Card(tags(group), label.x, label.y, color, title=title.text if title else ""))
    cards.extend(Card((), w.x, w.y-SELECT_CLICK_OFFSET_Y, title=w.text)
                 for w in unused_titles if w.text in names)
    return cards


def color_at(image, x, y):
    # 与原 Pipeline 使用相同的 HSV 范围，取著录标题色带，避开白字。
    half_width, half_height = COLOR_BAND_HALF_SIZE
    hsv = cv2.cvtColor(image[y-half_height:y+half_height, x-half_width:x+half_width], cv2.COLOR_BGR2HSV)
    hits = [name for name, (lo, hi) in COLORS.items()
            if cv2.countNonZero(cv2.inRange(hsv, (lo, 48, 83), (hi, 235, 255))) >= COLOR_MIN_PIXELS]
    return hits[0] if len(hits) == 1 else ""


def unavailable(text):
    return "售罄" in text or "已拥有" in text.replace("擁", "拥")


def shop_title(word, top, bottom):
    return (top <= word.y <= bottom and re.fullmatch(r"[\u3400-\u9fff]{2,8}", word.text)
            and not tags([word]) and not unavailable(word.text))


def price_texts(words, x, y):
    return {w.text for w in words if w.text.isdigit() and abs(w.x-x) < SHOP_COLUMN_RADIUS
            and abs(w.y-y-SHOP_PRICE_OFFSET_Y) <= SHOP_PRICE_TOLERANCE_Y}


def shop_cards(image, words, page, names=(), read_title=None):
    cards = []
    title_top, title_bottom = SHOP_TITLE_BANDS[page]
    nominal_y = SHOP_TITLE_CENTERS_Y[page]
    for x in SHOP_COLUMN_CENTERS:
        col = [w for w in words if abs(w.x - x) < SHOP_COLUMN_RADIUS]
        titles = [w for w in col if shop_title(w, title_top, title_bottom)]
        label_top, label_bottom = SHOP_TITLE_RETRY_LABEL_OFFSETS
        if not titles and read_title and tags(w for w in col
                                             if title_top+label_top <= w.y <= title_bottom+label_bottom):
            # 整片 OCR 漏掉卡名时，只补扫这张卡的标题色带。
            if not any(unavailable(w.text) and abs(w.y-nominal_y) <= SHOP_TITLE_RETRY_STATUS_RADIUS for w in col):
                half_width = SHOP_TITLE_RETRY_HALF_WIDTH
                roi = (x-half_width, title_top, 2*half_width, title_bottom-title_top+1)
                titles = [w for w in read_title(roi) if shop_title(w, title_top, title_bottom)]
        if not titles:
            continue
        title = min(titles, key=lambda w: (w.text not in names, abs(w.y-nominal_y)))
        y = title.y
        status_top, status_bottom = SHOP_STATUS_OFFSETS
        if any(unavailable(w.text) for w in col if y+status_top <= w.y <= y+status_bottom):
            continue
        label_top, label_bottom = SHOP_LABEL_OFFSETS
        labels = tags(w for w in col if y+label_top <= w.y <= y+label_bottom)
        color = color_at(image, x, y)
        amounts = price_texts(col, x, y)
        free = bool(amounts) and amounts.issubset(FREE_AMOUNTS)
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
        self.colors = config.get("colors", DEFAULT_COLOR_ORDER)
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

    def log_cards(self, prefix, cards, *, highlight=False):
        plain = prefix + "  " + (" / ".join(describe_card(card) for card in cards) or "未识别到商品")
        names = (self.names or ()) if highlight else ()
        order = self.order if highlight else ()
        if cards and getattr(self, "ctx", None) is not None:
            rich = escape(prefix) + "  " + " / ".join(
                describe_card(card, rich=True, names=names, order=order) for card in cards
            )
            # MFAA 的 Agent 标准输出是纯文本，富文本走节点的 focus 通知。
            node = "重楼Agent-显示著录日志"
            try:
                result = self.ctx.run_task(node, {node: {
                    "recognition": {"type": "DirectHit"},
                    "action": {"type": "DoNothing"},
                    "pre_delay": 0,
                    "post_delay": 0,
                    "focus": {"Node.Action.Succeeded": rich},
                }})
                if result is not None:
                    if get_logger_backend() == "loguru":
                        logger.bind(console=False).info(plain)
                    return
            except Exception:
                pass
        logger.info(plain)

    def select(self):
        # Agent 省去了原来的检查节点，给卡片入场动画留出时间。
        time.sleep(0.5)
        candidates = []
        for _ in range(3):
            image = self.screen()
            if not self.match(SELECT_PAGE, image):
                time.sleep(0.4)
                continue
            labels = self.ocr(image, SELECT_LABEL_ROI)
            titles = self.ocr(image, SELECT_TITLE_ROI)
            candidates = choices(labels, titles, self.names or (), image)
            card = choose(candidates, self.order, DEFAULT_COLOR_ORDER, self.names)
            if card:
                self.log_cards("重楼·著录候选", candidates)
                self.click(card.x, card.y+SELECT_CLICK_OFFSET_Y)
                self.log_cards("选择", [card], highlight=True)
                # 确认和后续流程仍由著录-确认选择负责。
                return True
            time.sleep(0.4)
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
        time.sleep(0.5)
        self.check()
        if not self.controller.post_swipe(*SHOP_SWIPES[page]).wait().status.succeeded:
            raise RuntimeError("商店滑动失败")
        time.sleep(0.8)
        return self.read_shop()

    def row(self, image, page):
        words = self.ocr(image, SHOP_LIST_ROI)
        cards = shop_cards(image, words, page, self.names or (), lambda roi: self.ocr(image, roi))
        if page == 0 and cards and cards[0].x == SHOP_COLUMN_CENTERS[0]:
            card = cards[0]
            cards[0] = replace(card, free=self.is_free_shop(image, words, card))
        return cards

    def is_free_shop(self, image, words, card):
        amounts = price_texts(words, card.x, card.y)
        if amounts.difference(FREE_AMOUNTS):
            return False
        # 整片 OCR 可以漏字，但必须有完整价格栏的局部识别支持。
        votes = int(bool(amounts))
        local_match = False
        for dx, dy, width, height in SHOP_FREE_ROI_OFFSETS:
            roi = (card.x+dx, card.y+dy, width, height)
            amounts = price_texts(self.ocr(image, roi, 0.55), card.x, card.y)
            if amounts.difference(FREE_AMOUNTS):
                return False
            if amounts:
                votes += 1
                local_match = True
        return local_match and votes >= 2

    def act(self, name, hit):
        self.check()
        result = self.ctx.run_action(name, hit.box)
        if not result or not result.success:
            time.sleep(0.4)

    def dismiss(self, image):
        # CustomAction 内只执行命中的动作，然后回到原操作，不运行该节点的 next。
        for name in POPUPS:
            hit = self.match(name, image)
            if hit:
                self.act(name, hit)
                return True
        return False

    def button(self, image, roi, text):
        matches = [word for word in self.ocr(image, roi) if word.text == text]
        return matches[0] if len(matches) == 1 else None

    def purchase(self, card, *, free_sweep=False):
        # 左侧外框直接进入确认，避开词条说明和卡面详情。
        dx, dy = SHOP_CLICK_OFFSET
        self.click(card.x+dx, card.y+dy, post_delay=1.5)
        outcome = "skip"
        open_attempts = 1
        purchase_attempts = 0
        confirm_attempts = 0
        shortage_attempts = 0
        tag_dismissals = 0
        for _ in range(14):
            im = self.screen()
            lack = self.match(SHORTAGE, im)
            if lack:
                if shortage_attempts >= 3:
                    return "exit", None
                shortage_attempts += 1
                outcome = "short"
                self.act(SHORTAGE, lack)
            elif self.match(CONFIRM_PURCHASE, im):
                if outcome in ("paid", "uncertain_price", "cancelled"):
                    self.cancel(im)
                    continue
                if outcome in ("short", "unavailable"):
                    time.sleep(0.35)
                    continue
                button = self.button(im, CONFIRM_BUTTON_ROI, "确定")
                if not button:
                    time.sleep(0.35)
                    continue
                words = self.ocr(im, CONFIRM_MESSAGE_ROI)
                message = "".join(w.text for w in sorted(words, key=lambda w: (w.y//25, w.x)))
                if free_sweep:
                    transition = free_price_transition(confirmation_amounts(message))
                    if transition:
                        logger.info("零元购出现非免费金额，取消购买")
                        outcome = transition
                        self.cancel(im)
                        continue
                elif not card.title or card.title not in message:
                    outcome = "cancelled"
                    self.cancel(im)
                    continue
                if confirm_attempts >= 3:
                    return "exit", None
                self.click(button.x, button.y, post_delay=2.0)
                confirm_attempts += 1
                outcome = "bought"
            elif self.match(PURCHASE, im):
                if confirm_attempts or outcome in ("short", "paid", "uncertain_price", "cancelled", "unavailable"):
                    time.sleep(0.35)
                    continue
                button = self.button(im, PURCHASE_BUTTON_ROI, "购买")
                if not button:
                    time.sleep(0.35)
                    continue
                info = self.ocr(im, DETAILS_ROI)
                if any(unavailable(w.text) for w in info):
                    outcome = "unavailable"
                    if not self.dismiss(im):
                        time.sleep(0.35)
                    continue
                if not any(w.text == card.title for w in info):
                    if not self.dismiss(im):
                        time.sleep(0.35)
                    continue
                if purchase_attempts >= 3:
                    return "exit", None
                self.click(button.x, button.y, post_delay=2.0)
                purchase_attempts += 1
                outcome = "bought"
            elif outcome == "skip" and any(
                "包含此标签的著录强化" in w.text for w in self.ocr(im, SHOP_TAG_POPUP_ROI, 0.65)
            ):
                if tag_dismissals >= 2:
                    return "exit", None
                self.click(*SHOP_TAG_DISMISS_POINT)
                tag_dismissals += 1
            elif self.dismiss(im):
                continue
            elif self.match(SHOP, im):
                # 商品页没有打开，或关闭误点的词条说明后回到了列表。
                if outcome == "skip" and not purchase_attempts and not confirm_attempts:
                    cards = shop_cards(im, self.ocr(im, SHOP_LIST_ROI), card.page, (card.title,))
                    target = next((c for c in cards if c.same_item(card)), None)
                    if target and open_attempts < 3:
                        self.click(target.x+dx, target.y+dy, post_delay=1.5)
                        open_attempts += 1
                        continue
                return outcome, im
            else:
                time.sleep(0.35)
        return "exit", None

    def cancel(self, image):
        for w in self.ocr(image, CANCEL_BUTTON_ROI):
            if w.text == "取消":
                self.click(w.x, w.y)
                return
        time.sleep(0.35)

    def free_shop(self, image):
        logger.info("零元购模式启动，开始扫货")
        tried = []
        for _ in range(len(SHOP_COLUMN_CENTERS) * len(SHOP_TITLE_BANDS)):
            words = self.ocr(image, SHOP_LIST_ROI)
            left = SHOP_COLUMN_CENTERS[0]
            top, bottom = SHOP_TITLE_BANDS[0]
            status_top, status_bottom = SHOP_STATUS_OFFSETS
            if any("售罄" in w.text and abs(w.x-left) < SHOP_COLUMN_RADIUS
                   and top+status_top <= w.y <= bottom+status_bottom for w in words):
                logger.info("重楼-商店已买空")
                return "done", None
            cards = shop_cards(image, words, 0, read_title=lambda roi: self.ocr(image, roi))
            card = next((c for c in cards if c.x == left), None)
            if not card or any(card.same_item(old) for old in tried):
                return "done", None
            transition = free_price_transition(price_texts(words, card.x, card.y))
            if transition:
                return transition, image
            tried.append(card)
            result, image = self.purchase(card, free_sweep=True)
            if result == "exit":
                return "exit", None
            if result == "short":
                logger.info("铜斧刃不足，结束购物")
                return "done", None
            if result in ("paid", "uncertain_price"):
                return result, image
            if result == "bought":
                self.log_cards("已购买", [card])
        return "done", None

    def shop(self):
        # 计划和购买记录只在这次进店期间存在，退出或异常均不会带到下一家。
        top_image = self.read_shop()
        top = self.row(top_image, 0)
        if top and top[0].x == SHOP_COLUMN_CENTERS[0] and top[0].free:
            outcome, shop_image = self.free_shop(top_image)
            if outcome == "exit":
                return False
            if outcome == "uncertain_price":
                logger.info("零元购读到未确认金额，结束购物")
                return True
            if outcome != "paid":
                return True
            logger.info("零元购读到付费金额，切换到正常购物")
            top = self.row(shop_image, 0)

        page = 1
        visible = self.row(self.move(page), page)
        cards = top + visible
        self.log_cards("重楼·商店候选", cards)
        blocked = set()
        plan = ranked(cards, self.order, self.colors, self.names)
        seen = cards.copy()
        for _ in range(len(SHOP_COLUMN_CENTERS) * len(SHOP_TITLE_BANDS)):
            plan = [c for c in plan if c.color not in blocked]
            if not plan:
                break
            target = plan.pop(0)
            for attempt in range(2):
                if attempt:
                    page = 1-page
                    visible = self.row(self.move(page), page)
                card = next((c for c in visible if c.same_item(target)), None)
                if card:
                    break
            if not card:
                continue
            result, shop_image = self.purchase(card)
            if result == "exit":
                return False
            if result == "bought":
                self.log_cards("已购买", [card], highlight=True)
            elif result == "short":
                self.log_cards("铜斧刃不足，跳过", [card])
                # 铜斧刃不足时，跳过同色和更贵的颜色。颜色未知时只跳过当前商品。
                if card.color:
                    blocked.update(COLOR_COST_ORDER[COLOR_COST_ORDER.index(card.color):])
            visible = self.row(shop_image, page)
            newly_visible = [c for c in visible if not c.free and not any(c.same_item(old) for old in seen)]
            if newly_visible:
                seen.extend(newly_visible)
                plan = ranked(plan + newly_visible, self.order, self.colors, self.names)
                self.log_cards("识别到", newly_visible)
        return True


def confirmation_amounts(text):
    text = text.translate(TRANSLATE)
    amounts = re.findall(rf"(?<![0-9,.，．])([0-9]+(?:[,，][0-9]{{3}})*)(?:个|枚)?{re.escape(CURRENCY)}", text)
    return {re.sub("[,，]", "", amount) for amount in amounts}


def free_price_transition(amounts):
    """只有明确的商店定价才能从零元购切回普通购物。"""
    paid = amounts.difference(FREE_AMOUNTS)
    if not paid:
        return None
    return "paid" if paid.issubset(PAID_AMOUNTS) else "uncertain_price"


@AgentServer.custom_action("ChonglouRecords")
class ChonglouRecords(CustomAction):
    def run(self, context, argv):
        try:
            session = Session(context)
            if argv.node_name == SELECT_ACTION:
                ok = session.select()
            elif argv.node_name == SHOP_ACTION:
                ok = session.shop()
            else:
                ok = False
        except InterruptedError:
            return CustomAction.RunResult(success=False)
        except Exception:
            ok = False
        if not ok:
            if argv.node_name == SHOP_ACTION:
                logger.info("尝试退出酎金市")
            elif argv.node_name == SELECT_ACTION:
                logger.info("未能完成选择，进入超时处理")
        return CustomAction.RunResult(success=ok)
