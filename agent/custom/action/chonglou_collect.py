"""杳杳重楼行收集与挑战任务。支持指定著录模式从选路、幻境或著录续跑。"""

import re
import subprocess
import sys
import time

import cv2 as cv
import numpy as np
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction

from .chonglou_books import ALIASES, BAR, BOOKS, OCR, RANKS, read_progress
from .whale_farm import choose, hit, ref, signature, unchanged


def book_wall_x(frame):
    """只检查当前可走的一排，分叉选最左侧亮起的传音璧，终点沿用居中点击。"""
    # 头像会遮住璧面。只匹配当前行亮起的名牌，避免误点中间灰色分支。
    row = frame[555:625]
    scores = cv.matchTemplate(row, ref("portal_wall"), cv.TM_CCOEFF_NORMED)
    for center in (135, 248, 360, 473, 585):
        if scores[:, center - 56 : center - 39].max() >= 0.82:
            return center
    end = cv.matchTemplate(row[:, 300:420], ref("portal_end"), cv.TM_CCOEFF_NORMED)
    return 360 if end.max() >= 0.82 else None


def seal_portal(frame, blocked=None):
    """全宽找天通幻境红色名牌，避开不可达的灰色同名节点。"""
    template = ref("fork")[606:635, 303:417]
    scores = cv.matchTemplate(frame[585:651], template, cv.TM_CCOEFF_NORMED)
    # 逐块检查，避免灰色名牌遮蔽其他可达候选。
    for _ in range(3):
        _, score, _, (x, y) = cv.minMaxLoc(scores)
        if score < 0.69:
            break
        center = x + 57
        region = frame[585 + y : 614 + y, x : x + 114].astype(np.int16)
        blue, green, red = cv.split(region)
        active = np.count_nonzero((red > 90) & (red - np.maximum(blue, green) > 52))
        print("天通幻境候选", center, round(score, 3), "红色像素", active, flush=True)
        if active >= 150:
            return center
        if score >= 0.72 and active < 50 and blocked is not None:
            blocked.append(center)
        scores[:, max(0, x - 90) : x + 91] = -1
    return None


def seal_route(frame, selected, candidates):
    blocked = []
    x = seal_portal(frame, blocked)
    if x is not None:
        return "天通幻境", x, 546
    if blocked and not any(item[0] == "天通幻境" for item in candidates):
        return "幻境不可达", blocked[0], 546
    if len(candidates) < 2 or selected[0] == "天通幻境":
        return selected
    # 下一排未点亮，只用于选当前可走的同侧分支。
    scores = cv.matchTemplate(
        frame[318:385], ref("fork")[606:635, 303:417], cv.TM_CCOEFF_NORMED
    )
    _, score, _, (left, _) = cv.minMaxLoc(scores)
    target = left + 57
    if score >= 0.72 and abs(target - 360) > 100:
        print("下一排天通幻境", target, round(score, 3), flush=True)
        return min([selected, *candidates], key=lambda q: abs(q[1] - target))
    return selected


class Stop(Exception):
    """无法安全继续当前任务。"""


def require(ok, message):
    if not ok:
        raise Stop(message)


class Screen:
    def __init__(self, context):
        self.ctx = context
        self.tasker = context.tasker
        self.ctl = self.tasker.controller

    def capture(self):
        require(not self.tasker.stopping, "任务停止")
        a = self.ctl.post_screencap().wait().get()
        require(a is not None and a.shape == (1280, 720, 3), "需要简中竖屏 720×1280")
        return a

    def rows(self, a, roi):
        result = self.ctx.run_recognition(
            OCR, a, {OCR: {"recognition": {"param": {"roi": roi}}}}
        )
        if not result or not result.hit:
            return []
        return sorted(
            (x + w // 2, y + h // 2, re.sub(r"\s+", "", v.text))
            for v in result.filtered_results
            for x, y, w, h in [v.box]
        )

    def text(self, a, roi):
        return "".join(v for _, _, v in self.rows(a, roi))

    def wait(self, seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            require(not self.tasker.stopping, "任务停止")
            time.sleep(0.1)

    def tap(self, x, y, delay=1.3):
        require(
            not self.tasker.stopping
            and self.ctl.post_click(int(x), int(y)).wait().succeeded,
            "点击失败",
        )
        self.wait(delay)

    def scroll(self, start, end):
        require(
            not self.tasker.stopping
            and self.ctl.post_swipe(346, start, 346, end, 530).wait().succeeded,
            "滑动失败",
        )
        self.wait(1)

    def task(self, key, override=None):
        result = self.ctx.run_task(key, override or {})
        require(result and result.status.succeeded, key + "执行失败")


def part_button(rows, stage, part):
    # 夔雷两行固定；魂瓶要先滑到顶或底，再核对编号与同一行按钮。
    if stage == 1 and part in (1, 2):
        title = "夔雷初动"
        y = 790 + 280 * (part - 1)
        header = 610
    elif stage == 2 and part in (1, 2, 3, 4):
        title = "魂瓶倾夜"
        y = 405 + 280 * (part - 1) if part < 4 else 1000
        header = 231
        require(
            any(
                x < 64 and abs(v - y) < 50 and s.endswith("壹贰叁肆"[part - 1])
                for x, v, s in rows
            ),
            "未识别魂瓶关卡编号",
        )
    else:
        raise Stop("关卡编号错误")
    require(
        any(x < 210 and abs(v - header) < 40 and s == title for x, v, s in rows),
        "难度不符",
    )
    buttons = [
        (x, v) for x, v, s in rows if 490 < x < 640 and abs(v - y) < 45 and "挑战" in s
    ]
    require(len(buttons) == 1, "未找到唯一挑战按钮")
    return buttons[0]


@AgentServer.custom_action("ChonglouPart")
class ChonglouPart(CustomAction):
    def run(self, context, argv):
        try:
            ui = Screen(context)
            params = context.get_node_data("重楼-收集")["attach"]
            stage, part = params["stage"], params["part"]
            if stage == 2:
                ui.scroll(460, 1030) if part < 4 else ui.scroll(1020, 420)
            ui.tap(*part_button(ui.rows(ui.capture(), [0, 0, 720, 1280]), stage, part))
            return True
        except Stop as e:
            print(e, flush=True)
            return False


def atlas_target(levels):
    require(set(levels) == set(BAR), "图鉴进度读取不完整")
    return max((k for k in RANKS if levels[k] < 16), key=levels.get, default="")


def goods(rows, expected_y):
    products = []
    for x, y, s in rows:
        name = ALIASES.get(s, s)
        if (
            name not in BOOKS
            or abs(y - expected_y) > 38
            or any(
                abs(u - x) < 70 and abs(v - y) < 80 and "售罄" in text
                for u, v, text in rows
            )
        ):
            continue
        prices = [
            int(p)
            for u, v, p in rows
            if abs(x - u) < 53 and 127 < v - y < 204 and p in ("300", "600", "1500")
        ]
        if len(prices) == 1:
            products.append((name, prices[0], x, y))
    return products


def purchase(items, progress, target, balance):
    choices = []
    for name, price, x, y in items:
        tags = [k for k in RANKS if name in RANKS[k] and progress[k] < 16]
        wanted = target in tags
        upgrade = any(progress[k] in (4, 9, 15) for k in tags)
        if price > balance or not tags or (target and not wanted and not upgrade):
            continue
        choices.append(((wanted, upgrade, len(tags), -price), name, price, x, y))
    return max(choices, default=None)


def on_route_map(frame):
    if not hit(frame, "map", 260, 956, 201, 29, 0.72):
        return False
    # 天通幻境中也有选路提示，需排除幻境和其他非选路操作。
    candidates = []
    node = choose(frame, None, lambda _: 0, candidates=candidates)
    return bool(candidates) or bool(node and node[0] == "最终首领")


def return_button(frame):
    if not hit(frame, "done", 277, 160, 162, 72):
        return None
    scores = cv.matchTemplate(
        frame[1000:1100], ref("done")[1026:1067, 453:573], cv.TM_CCOEFF_NORMED
    )
    _, score, _, (x, y) = cv.minMaxLoc(scores)
    if score >= 0.83:
        return x + 60, y + 1020
    return None


def selected_card(frame, x, top):
    # 头像外侧的红色选中框，避开密探立绘和属性图标。
    for offset in (-59, 59):
        strip = frame[top + 12 : top + 130, x + offset - 2 : x + offset + 2].astype(
            np.int16
        )
        blue, green, red = cv.split(strip)
        if np.mean(red - green) < 12 or np.mean(red - blue) < 3:
            return False
    return True


class Collection(Screen):
    def equip_first(self, frame):
        for top in (792, 1027):
            for x in (98, 228, 358, 488, 618):
                require(
                    hit(frame, "special", 224, 741, 272, 29, 0.78), "未确认密探列表"
                )
                if not selected_card(frame, x, top):
                    self.tap(x, top + 76, 0.9)
                    frame = self.capture()
                require(
                    hit(frame, "special", 224, 741, 272, 29, 0.78), "密探选择页发生变化"
                )
                if not selected_card(frame, x, top):
                    continue
                self.tap(513, 1216, 1)
                dialog = self.capture()
                msg = self.text(dialog, [90, 516, 540, 128])
                require(
                    "确认选择" in msg
                    and "获得祝福" in msg
                    and "确定" in self.text(dialog, [375, 700, 220, 80]),
                    "未确认胜形佩装备弹窗",
                )
                self.tap(483, 741, 2)
                after = self.capture()
                require(
                    not hit(after, "special", 224, 741, 272, 29, 0.78)
                    and "确认选择" not in self.text(after, [90, 516, 540, 128]),
                    "胜形佩装备未完成",
                )
                print("胜形佩已确认", msg, flush=True)
                return
        raise Stop("可见列表中没有可确认选中的密探")

    def home(self):
        a = self.capture()
        button = return_button(a)
        if button:
            self.tap(*button, 2)
            a = self.capture()
        require("旧宅卷宗" in self.text(a, [0, 1175, 158, 87]), "请从活动首页开始")

    def atlas(self, book, auto):
        self.tap(65, 1117)
        require(
            "考时录" in self.text(self.capture(), [0, 910, 153, 150]), "找不到考时录"
        )
        self.tap(65, 970)
        self.tap(555 if book else 360, 275)
        a = self.capture()
        require("考时录" in self.text(a, [0, 115, 235, 118]), "图鉴未打开")
        # 高亮选项有白色背景，不能误读相邻图鉴的收集度。
        x = 555 if book else 360
        require(a[249:302, x - 60 : x + 60].mean() > 78, "图鉴标签未选中")
        total = re.search(r"已收集(\d{1,2})/12", self.text(a, [0, 310, 260, 100]))
        require(total and int(total[1]) <= 12, "无法读取收集度")
        full = int(total[1]) == 12
        target = ""
        if book and auto and not full:
            levels = {}
            for top in (True, False):
                self.scroll(500, 1090) if top else self.scroll(1120, 495)
                a = self.capture()
                # 两列分别是习风/流光和候气/参伐。固定滚动端点避免错行。
                for k, x, y in (
                    [(BAR[0], 190, 797), (BAR[1], 510, 977)]
                    if top
                    else [(BAR[2], 190, 832), (BAR[3], 510, 1030)]
                ):
                    m = re.fullmatch(
                        r"(\d{1,2})/16", self.text(a, [x - 86, y - 54, 172, 106])
                    )
                    require(m and int(m[1]) <= 16, "无法读取" + k)
                    levels[k] = int(m[1])
            target = atlas_target(levels)
            require(target, "图鉴进度不一致")
        self.tap(65, 65)
        self.home()
        return full, target

    def shop(self, target):
        bought = set()
        for _ in range(7):
            pages = []
            for top in (True, False):
                self.scroll(480, 975) if top else self.scroll(948, 390)
                a = self.capture()
                require(hit(a, "store", 35, 167, 131, 49), "商店页面已变化")
                rows = self.rows(a, [0, 0, 720, 1280])
                pages.extend(
                    (n, p, x, y, top)
                    for n, p, x, y in goods(rows, 580 if top else 630)
                    if n not in bought
                )
            balance = self.text(a, [555, 42, 115, 67])
            progress = read_progress([(x, s) for x, y, s in rows if 1190 < y < 1250])
            if (
                not balance.isdecimal()
                or len(progress) != 4
                or progress.get(target) == 16
            ):
                break
            pick = purchase(
                [item[:4] for item in pages], progress, target, int(balance)
            )
            if not pick:
                break
            _, name, price, x, y = pick
            if (*pick[1:], True) in pages:
                self.scroll(480, 975)
            self.tap(x, y)
            a = self.capture()
            require(
                "购买" in self.text(a, [218, 925, 285, 90])
                and self.text(a, [285, 869, 165, 70]) == str(price),
                "商品详情价格不符",
            )
            self.tap(360, 970)
            a = self.capture()
            msg = self.text(a, [65, 510, 598, 146])
            require(
                name in msg
                and "购买" in msg
                and re.search(r"(?<!\d)" + str(price) + r"(?!\d)", msg)
                and "确定" in self.text(a, [385, 701, 214, 85]),
                "购买确认信息不符",
            )
            self.tap(485, 742, 2)
            require(
                "获得奖励" in self.text(self.capture(), [190, 250, 355, 170]),
                "未确认获得商品",
            )
            bought.add(name)
            self.tap(360, 1020, 2)
            for _ in range(6):
                a = self.capture()
                if hit(a, "store", 35, 167, 131, 49):
                    break
                q = choose(a)
                require(q and q[0] in ("激活强化", "事件奖励"), "购买后有未识别弹窗")
                self.tap(*q[1:], 2)
            require(hit(self.capture(), "store", 35, 167, 131, 49), "未返回商店")
        self.tap(65, 65)

    def settle(self):
        # 地图过渡期间会提前显示选路提示。只重试返回，不重复提交结算。
        self.wait(1.5)
        last = None
        attempts = 0
        for _ in range(16):
            a = self.capture()
            if hit(a, "done", 277, 160, 162, 72):
                return
            if on_route_map(a):
                current = cv.resize(a[460:650], (72, 19), interpolation=cv.INTER_AREA)
                if last is not None and cv.absdiff(last, current).mean() < 15:
                    require(attempts < 4, "返回重试三次后仍在选路地图")
                    attempts += 1
                    print("提前结算，点击返回", attempts, flush=True)
                    self.tap(65, 65, 1.6)
                    last = None
                    continue
                last = current
            else:
                last = None
                if "挑战尚未结束" in self.text(
                    a, [65, 514, 610, 142]
                ) and "直接结算" in self.text(a, [370, 697, 236, 90]):
                    break
            self.wait(0.55)
        else:
            raise Stop("未确认直接结算或地图未稳定")

        self.tap(485, 741, 2)
        confirmed = False
        for _ in range(8):
            a = self.capture()
            if return_button(a):
                print("提前结算成功", flush=True)
                return
            if not confirmed and not hit(a, "done", 277, 160, 162, 72):
                msg = self.text(a, [65, 505, 600, 155])
                if "结算" in msg and "确定" in self.text(a, [370, 697, 236, 90]):
                    self.tap(485, 741, 2)
                    confirmed = True
                    continue
            self.wait(0.55)
        raise Stop("未检测到结算页返回地图按钮")

    def book_defeat(self, a):
        # 与邺城共用失败印章，另兼容通用战败页。
        stamp = cv.matchTemplate(
            a[529:679, 445:596], ref("../yecheng/fail"), cv.TM_CCOEFF_NORMED
        )
        return (
            stamp.max() >= 0.82
            or "去提升" in self.text(a, [291, 826, 136, 54])
            or bool(
                re.search(
                    "战斗失败|挑战失败|战败|败北", self.text(a, [120, 90, 480, 390])
                )
            )
        )

    def finish_book_battle(self, a, timeout):
        """只在确认战斗状态时退出，等到结算或首页才交还外层次数循环。"""
        print("收集著录：战斗超时" if timeout else "收集著录：战败", flush=True)
        exits = 0
        for _ in range(16):
            if return_button(a) or "旧宅卷宗" in self.text(a, [0, 1175, 158, 87]):
                return
            if on_route_map(a):
                self.settle()
                return
            msg = self.text(a, [60, 480, 600, 197])
            buttons = self.rows(a, [45, 675, 630, 170])
            require(
                not re.search("购买|消耗|重试|复活", msg), "退出战斗时出现其他确认弹窗"
            )
            if "挑战尚未结束" in msg and any("直接结算" in t for _, _, t in buttons):
                self.settle()
                return
            confirm = next(
                (
                    (x, y)
                    for x, y, t in buttons
                    if t in ("确定", "确认", "退出", "退出战斗", "放弃", "撤退")
                ),
                None,
            )
            if confirm and re.search(
                "(退出|放弃|离开|撤退|结束).{0,8}(战斗|挑战)|战斗.{0,8}(退出|撤退|放弃)|是否撤退",
                msg,
            ):
                self.tap(*confirm, 2)
            elif self.book_defeat(a):
                if "定" in self.text(a, [280, 1080, 160, 100]):
                    self.tap(360, 1130, 2)
                else:
                    self.wait(0.7)
            elif timeout and (
                button := next(
                    (
                        (x, y)
                        for x, y, t in buttons
                        if t in ("退出战斗", "放弃战斗", "撤退")
                    ),
                    None,
                )
            ):
                self.tap(*button, 1.6)
            elif (
                timeout
                and exits < 2
                and not any(t in ("确定", "取消", "确认") for _, _, t in buttons)
                and "回合" in self.text(a, [440, 0, 280, 112])
            ):
                exits += 1
                self.tap(65, 65, 1.6)
            else:
                self.wait(0.7)
            a = self.capture()
        raise Stop("战斗结束后未确认结算或返回地图，请接管")

    def play(self, params, target):
        seal = params["mode"] == "seal"
        buy = params["shop"] == "buy"
        order = ["终点", "最终首领", "首领"]
        if params["mode"] == "challenge":
            order += [
                "商店",
                "镇墓俑",
                "护陵兽",
                "遗赠",
                "照影壁",
                "助祭台",
                "迷雾",
                "占验",
                "天通幻境",
                "生祭灯",
            ]
        elif seal:
            order += [
                "天通幻境",
                "遗赠",
                "生祭灯",
                "助祭台",
                "商店",
                "照影壁",
                "占验",
                "迷雾",
                "护陵兽",
                "镇墓俑",
            ]
        else:
            order += [
                "商店",
                "镇墓俑",
                "护陵兽",
                "遗赠",
                "迷雾",
                "天通幻境",
                "照影壁",
                "占验",
                "助祭台",
                "生祭灯",
            ]
        if not buy and not seal:
            order.remove("商店")
            order.append("商店")
        book = params["mode"] == "book"
        if book:
            order.remove("天通幻境")
            order.append("天通幻境")
        last = prev = None
        repeat = 0
        finish = False
        discarded = 0
        start = time.monotonic()
        for _ in range(650):
            a = self.capture()
            candidates = [] if seal else None
            q = choose(a, last, order.index, candidates=candidates)
            if (
                seal
                and (not q or q[0] in order)
                and hit(a, "map", 260, 956, 201, 29, 0.72)
            ):
                if finish:
                    print("首次幻境完成，直接结算", flush=True)
                    self.settle()
                    return
                if not q or q[0] in order[3:]:
                    q = seal_route(a, q, candidates)
                if q and q[0] == "幻境不可达":
                    self.wait(0.6)
                    check = self.capture()
                    if not hit(check, "map", 260, 956, 201, 29, 0.72):
                        continue
                    blocked = []
                    if seal_portal(check, blocked) is not None or q[1] not in blocked:
                        continue
                    print("首个幻境不可达，直接结算", q[1], flush=True)
                    self.settle()
                    return
                print("胜形佩选路", candidates, "选择", q, flush=True)
            if q and q[0] == "商店" and buy and not seal:
                balance = self.text(a, [408, 50, 108, 57])
                if not balance.isdecimal() or int(balance) < 300:
                    fallback = order.copy()
                    fallback.remove("商店")
                    fallback.insert(-1 if book else len(fallback), "商店")
                    q = choose(a, last, fallback.index)
            if book and q and q[0] == "幻境":
                wall = book_wall_x(a)
                q = ("幻境", wall, 525) if wall is not None else None
            if book and last == "开始战斗":
                elapsed = time.monotonic() - start
                if q and q[0] == "结算":
                    return
                if not q and elapsed > 5 and (elapsed >= 300 or self.book_defeat(a)):
                    self.finish_book_battle(a, elapsed >= 300)
                    return
            if not q:
                if (
                    params["mode"] == "challenge"
                    and last == "开始战斗"
                    and time.monotonic() - start > 5
                ):
                    title = self.text(a, [120, 90, 480, 390])
                    require(
                        not re.search("战斗失败|挑战失败|战败|败北", title),
                        "战斗失败，请接管",
                    )
                require(
                    time.monotonic() - start < (300 if last == "开始战斗" else 18),
                    "未识别画面或战斗超时",
                )
                self.wait(0.8)
                continue
            n, x, y = q
            print("重楼", params["mode"], n, target, flush=True)
            if n == "结算":
                require(last == "确认通关", "非预期结算")
                return
            require(
                n
                not in (
                    "选关",
                    "鲸骨归墟",
                    "默认驭时器",
                    "确认驭时器",
                    "确认玉璧残片上限",
                ),
                "意外返回开局",
            )
            current = signature(n, a)
            repeat = repeat + 1 if n == last and unchanged(prev, current) else 0
            require(
                repeat < 2
                or n in ("幻境", "激活强化", "事件奖励", "传音壁直接放弃")
                and repeat < 5,
                "画面重复",
            )
            if n in order:
                if params["mode"] == "book" and params["early"] and target:
                    progress = read_progress(
                        [(u, s) for u, _, s in self.rows(a, [16, 1180, 682, 70])]
                    )
                    finish = progress.get(target) == 16
                if finish:
                    self.settle()
                    return
            if n == "著录" and seal:
                # 与 WhaleFarm 共用识别结果，直接确认当前选项。
                self.tap(x, y, 2.3)
            elif n == "著录":
                require(not repeat, "选录未生效")
                cfg = self.ctx.get_node_data("重楼-智能著录")["attach"]
                self.task(
                    "重楼-智能著录",
                    {"重楼-智能著录": {"attach": {**cfg, "target": target}}},
                )
                self.wait(2)
            elif n == "退出商店" and buy:
                self.shop(target)
            elif n == "传音壁直接放弃":
                if seal and (
                    discarded >= 2 or hit(a, "special", 293, 117, 127, 26, 0.78)
                ):
                    require(not finish, "角色胜形佩重复出现")
                    print("角色胜形佩", self.text(a, [125, 453, 465, 78]), flush=True)
                    self.equip_first(a)
                    finish = True
                else:
                    self.tap(x, y, 2)
                    if seal:
                        require(choose(self.capture()) != q, "放弃未生效")
                        discarded += 1
            else:
                self.tap(x, y, 8 if n == "开始战斗" else 2.5)
            prev, last = current, n
            start = time.monotonic()
        raise Stop("超过单局操作上限")

    def collect(self, params):
        rounds = str(params["rounds"])
        require(re.fullmatch("[1-9][0-9]{0,8}", rounds), "挑战次数无效")
        book = params["mode"] == "book"
        remaining = int(rounds)
        if book and not params["stop"] and params["target"] != "auto":
            frame = self.capture()
            node = choose(frame)
            resume = node[0] if node and node[0] in ("幻境", "著录") else None
            if not resume and on_route_map(frame):
                resume = "选路地图"
            if resume:
                print("续跑" + resume, flush=True)
                self.play(params, params["target"])
                remaining -= 1
        self.home()
        for _ in range(remaining):
            target = params["target"]
            if params["mode"] == "challenge":
                if target == "auto":
                    target = ""
            elif params["stop"] or (book and target == "auto"):
                full, goal = self.atlas(book, book and target == "auto")
                if full and params["stop"]:
                    return
                if book and target == "auto":
                    target = goal
            if params["mode"] == "seal":
                target = ""
            self.task("重楼-启动")
            self.play(params, target)
            self.home()


def notify():
    """仅在异常停机时提示，不更改系统音量。"""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["/usr/bin/afplay", "/System/Library/Sounds/Glass.aiff"])
        elif sys.platform == "win32":
            import winsound

            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        else:
            print("\a", flush=True)
    except (OSError, RuntimeError) as error:
        print("声音提醒失败", error, flush=True)


@AgentServer.custom_action("ChonglouCollect")
class ChonglouCollect(CustomAction):
    def run(self, context, argv):
        try:
            params = context.get_node_data(argv.node_name)["attach"]
            Collection(context).collect(params)
            return True
        except Stop as e:
            print("重楼任务停止", e, flush=True)
            if (
                params.get("mode") == "challenge"
                and params.get("alert", True)
                and not context.tasker.stopping
            ):
                notify()

            return False
