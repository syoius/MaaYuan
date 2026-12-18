"""杳杳重楼行：选择一次著录，供独立任务和刷取循环复用。"""

import re
import time

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction

# 类别的插入顺序是兄妹队优先级；游戏底栏的顺序不同。
RANKS = {
    "习风祈雨": "气朔 囚斗 起蛰 恩泽 雩祀 润泽 露重 兰时 炎霭 沃霖 雨晦 泽被 晴光 律风 煦风 岚风".split(),
    "参伐临斩": "夷岳 囚斗 雩祀 折悍 回荧 肃天 带煞 参戮 见历 衍涝 噬宙 断澜 肆暴 荧杀 决荡 溃围".split(),
    "流光坠野": "气朔 垂荒 横渡 妖彗 陨裳 参戮 追云 隐芒 灼天 飞星 流彗 继明 伴宿 饮虹 余萤 寸芒".split(),
    "候气成律": "云冻 苦雨 云散 妖彗 炎霭 雷驰 初阳 亢旱 衍涝 流霞 噬宙 焚风 雪暴 雨毒 霜陨 雾集".split(),
}
BAR = ("习风祈雨", "候气成律", "流光坠野", "参伐临斩")
ALIASES = {"见厉": "见历", "陨袭": "陨裳", "流霰": "流霞"}
BOOKS = {name for names in RANKS.values() for name in names}
OCR = "重楼-著录文字"


def priority(name, progress, preferred):
    """指定篇名 > 本次升阶数 > 核心篇 > 有效双标签 > 类别与类内名次。"""
    tags = [
        (i, names.index(name))
        for i, (group, names) in enumerate(RANKS.items())
        if name in names and progress.get(group, 0) < 16
    ]
    steps = sum(progress.get(list(RANKS)[i]) in (4, 9, 15) for i, _ in tags)
    core = any(rank < (5 if i == 0 else 4) for i, rank in tags)
    category, rank = min(tags, default=(len(RANKS), 16))
    return (name == preferred, steps, core, len(tags), -category, -rank)


def read_progress(rows):
    progress = {}
    for x, text in rows:
        match = re.fullmatch(r"(\d{1,2})/(5|10|16)", text)
        if not match:
            continue
        count, total = map(int, match.groups())
        slot = round((x - 102) / 170)
        if not 0 <= slot < 4 or abs(x - 102 - slot * 170) > 42:
            continue
        if count <= total and total == (5 if count < 5 else 10 if count < 10 else 16):
            progress[BAR[slot]] = count
    return progress


def read_cards(rows):
    rows = [(x, s) for x, s in rows if not re.fullmatch("[a-zA-Z0-9]", s)]
    # 只接受完整的二选一或三选一，防止漏识别中间卡时点错列。
    rows = sorted(rows)
    centers = {2: (245, 475), 3: (130, 360, 590)}.get(len(rows))
    if not centers:
        return {}
    cards = {}
    for (x, text), center in zip(rows, centers):
        name = ALIASES.get(text, text)
        if abs(x - center) > 30 or name not in BOOKS:
            return {}
        cards[center] = name
    return cards


def refresh_kind(mode, footer, score, complete, used):
    if mode == "off" or not complete or any(score[:3]) or score[3] != 1:
        return None
    if "刷新" not in footer:
        return None
    if "free" not in used and re.search(r"剩余免费次数[:：]1/1", footer):
        return "free"
    if not re.search(r"剩余次数[:：]" + ("1/2" if "paid" in used else "2/2"), footer):
        return None
    # 第二档要求本页已付首档。免费次数读不清时不消费。
    if (
        mode == "twice"
        and "paid" in used
        and "second" not in used
        and "免费" not in footer
    ):
        if re.search(r"消耗[:：]?100(?!\d)", footer):
            return "second"
    if mode in ("paid", "twice") and "paid" not in used and "免费" not in footer:
        if re.search(r"消耗[:：]?50(?!\d)", footer):
            return "paid"
    return None


def highlighted(frame, x):
    # 被选中的卡片顶部有一条高亮边框。
    return frame[338:342, x - 75 : x + 75, 2].mean() > 115


def confirm_card(cards, x, capture, inspect, click, stopping):
    """锁定本次决策。重读期间不再刷新，也不在候选变化后点击。"""
    for attempt in range(4):
        if stopping():
            return False
        frame = capture()
        current, _ = inspect(frame)
        if current and current != cards:
            print("著录候选已变化，取消确认", flush=True)
            return False
        if current:
            if highlighted(frame, x):
                if click(505, 1200):
                    print("著录已点击确认", cards[x], flush=True)
                    return True
                reason = "确认点击失败"
            else:
                click(x, 550)
                reason = "重新选中"
        else:
            reason = "识别不完整"
        print("著录确认复核", attempt + 1, cards[x], reason, flush=True)
        time.sleep(0.65)
    return False


@AgentServer.custom_action("ChonglouBooks")
class ChonglouBooks(CustomAction):
    def run(self, context, argv):
        tasker = context.tasker
        ctl = tasker.controller
        params = context.get_node_data(argv.node_name)["attach"]
        mode = params.get("refresh", "free")
        target = params.get("target", "")
        preferred = str(params.get("preferred", "")).strip()
        preferred = ALIASES.get(preferred, preferred)
        if mode not in ("free", "paid", "twice", "off") or (
            preferred and preferred not in BOOKS
        ):
            print("重楼：请检查刷新配置和指定著录名称", flush=True)
            return False

        def capture():
            if tasker.stopping:
                return None
            frame = ctl.post_screencap().wait().get()
            if frame is not None and frame.shape == (1280, 720, 3):
                return frame
            return None

        def read(frame, roi):
            override = {OCR: {"recognition": {"param": {"roi": roi}}}}
            result = context.run_recognition(OCR, frame, override)
            if not result or not result.hit:
                return []
            rows = []
            for item in result.filtered_results:
                x, _, w, _ = item.box
                rows.append((x + w // 2, re.sub(r"\s+", "", item.text)))
            return sorted(rows)

        def text(frame, roi):
            return "".join(s for _, s in read(frame, roi))

        def click(x, y):
            return not tasker.stopping and ctl.post_click(x, y).wait().succeeded

        def inspect(frame):
            if frame is None or "选择著录" not in text(frame, [210, 120, 287, 108]):
                return {}, ""
            footer = text(frame, [50, 1140, 620, 140])
            if "确认选择" not in footer:
                return {}, ""
            return read_cards(read(frame, [0, 470, 720, 85])), footer

        used = set()
        previous = None
        for _ in range(4):
            frame = capture()
            cards, footer = inspect(frame)
            for retry in range(3):
                if cards and cards != previous:
                    break
                if tasker.stopping:
                    return False
                time.sleep(0.5)
                frame = capture()
                cards, footer = inspect(frame)
            if not cards or cards == previous:
                print("重楼：未识别完整著录或刷新未生效，停止操作", flush=True)
                return False
            progress = read_progress(read(frame, [16, 1067, 682, 51]))
            scores = {
                x: priority(name, progress, preferred) for x, name in cards.items()
            }
            wanted = RANKS.get(target, []) if progress.get(target, 0) < 16 else []

            def rank(x):
                name = cards[x]
                return (
                    name in wanted,
                    -wanted.index(name) if name in wanted else 0,
                    scores[x],
                )

            x = max(scores, key=rank)
            score = scores[x]
            if wanted:
                score = (cards[x] in wanted, 0, False, 1)
            kind = refresh_kind(mode, footer, score, len(progress) == 4, used)
            price = 100 if kind == "second" else 50
            if kind in ("paid", "second"):
                balance = text(frame, [408, 50, 108, 57])
                if not balance.isdecimal() or int(balance) < price:
                    kind = None
            print("重楼著录", cards, progress, kind or cards[x], flush=True)
            if not kind:
                return confirm_card(
                    cards, x, capture, inspect, click, lambda: tasker.stopping
                )

            if not click(200, 1200):
                return False
            if kind in ("paid", "second"):
                time.sleep(0.8)
                popup = capture()
                if popup is None:
                    return False
                prompt = text(popup, [75, 505, 570, 125])
                cost = text(popup, [282, 648, 185, 74])
                if "刷新" not in prompt or not re.fullmatch(
                    rf"消耗[:：]?{price}", cost
                ):
                    return False
                if "确定" not in text(popup, [370, 706, 230, 75]) or not click(
                    485, 742
                ):
                    return False
            used.add(kind)
            previous = cards
            time.sleep(1.5)
        return False
