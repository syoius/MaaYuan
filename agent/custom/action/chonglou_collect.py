"""杳杳重楼行收集与挑战任务。只从选关页或结算页接管。"""

import re
import subprocess
import sys
import time

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction

from .chonglou_books import ALIASES, BAR, BOOKS, OCR, RANKS, read_progress
from .whale_farm import choose, hit, signature, unchanged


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


class Collection(Screen):
    def home(self):
        a = self.capture()
        if hit(a, "done", 277, 160, 162, 72) and hit(a, "done", 453, 1026, 120, 41):
            self.tap(512, 1048, 2)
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
        self.tap(65, 65)
        a = self.capture()
        require(
            "挑战尚未结束" in self.text(a, [65, 514, 610, 142])
            and "直接结算" in self.text(a, [370, 697, 236, 90]),
            "未确认直接结算",
        )
        self.tap(485, 741, 2)
        a = self.capture()
        if not hit(a, "done", 277, 160, 162, 72):
            msg = self.text(a, [65, 505, 600, 155])
            require(
                "结算" in msg and "确定" in self.text(a, [370, 697, 236, 90]),
                "未识别结算确认",
            )
            self.tap(485, 741, 2)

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
        last = prev = None
        repeat = 0
        finish = False
        start = time.monotonic()
        for _ in range(650):
            a = self.capture()
            q = choose(a, last, order.index)
            if q and q[0] == "商店" and buy and not seal:
                balance = self.text(a, [408, 50, 108, 57])
                if not balance.isdecimal() or int(balance) < 300:
                    q = choose(
                        a, last, lambda n: len(order) if n == "商店" else order.index(n)
                    )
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
            if n == "著录":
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
                role = self.text(a, [125, 453, 465, 78])
                if (
                    seal
                    and "胜形佩" in role
                    and "密探记忆碎片" in self.text(a, [175, 84, 370, 86])
                ):
                    print("已遇到", role, flush=True)
                    finish = True
                self.tap(x, y, 2)
            else:
                self.tap(x, y, 8 if n == "开始战斗" else 2.5)
            prev, last = current, n
            start = time.monotonic()
        raise Stop("超过单局操作上限")

    def collect(self, params):
        rounds = str(params["rounds"])
        require(re.fullmatch("[1-9][0-9]{0,8}", rounds), "挑战次数无效")
        book = params["mode"] == "book"
        self.home()
        for _ in range(int(rounds)):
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
            if params["mode"] == "seal" and target == "auto":
                _, target = self.atlas(True, True)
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
