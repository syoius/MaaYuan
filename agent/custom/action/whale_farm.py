from pathlib import Path
from functools import lru_cache
import time
import cv2 as c
import numpy as np
from maa.custom_action import CustomAction
from maa.agent.agent_server import AgentServer


# Development uses assets/resource, packaged builds use resource.
_ROOT = Path(__file__).resolve().parents[3]
_IMAGES = (
    _ROOT / "assets" if (_ROOT / "assets/resource").is_dir() else _ROOT
) / "resource/base/image/whale"


@lru_cache(None)
def ref(n):
    return c.imdecode(
        np.fromfile(_IMAGES / (n + ".png"), dtype=np.uint8),
        c.IMREAD_COLOR,
    )


def hit(a, n, x, y, w, h, t=0.85):
    b = ref(n)[y : y + h, x : x + w]
    return c.matchTemplate(a[y : y + h, x : x + w], b, c.TM_CCOEFF_NORMED)[0, 0] > t


PRIORITY = (
    "终点",
    "最终首领",
    "首领",
    "遗赠",
    "助祭台",
    "占验",
    "商店",
    "迷雾",
    "照影壁",
    "护陵兽",
    "镇墓俑",
    "生祭灯",
    "天通幻境",
)


def route_priority(name):
    return PRIORITY.index(name)


def choose(a, previous=None):
    # Only accept the shard cap warning at entry or when resuming on that dialog.
    if (
        previous in (None, "鲸骨归墟", "确认玉璧残片上限")
        and hit(a, "jade_limit", 95, 548, 532, 59, 0.88)
        and hit(a, "jade_limit", 382, 722, 209, 43, 0.85)
    ):
        return "确认玉璧残片上限", 485, 742

    # Always select the left card first, even when a choice is already highlighted.
    if (
        c.matchTemplate(
            a[140:235, 235:480], ref("blessingchoice"), c.TM_CCOEFF_NORMED
        ).max()
        > 0.88
    ):
        enabled = a[1188:1212, 400:449, 2].mean() - a[1188:1212, 400:449, 0].mean() > 25
        if previous == "选择左侧祝福" and enabled:
            return "确认祝福", 360, 1200
        return "选择左侧祝福", 245, 595
    if (
        c.matchTemplate(a[325:475, 180:540], ref("bless"), c.TM_CCOEFF_NORMED).max()
        > 0.85
        and a[:130].mean() < 40
    ):
        return "密探祝福", 360, 970
    # All reward sources can trigger this overlay. Match the invariant title only.
    if (
        c.matchTemplate(a[345:445, 240:480], ref("strength"), c.TM_CCOEFF_NORMED).max()
        > 0.88
        and a[900:970, 200:520].mean() < 85
    ):
        return "激活强化", 360, 930

    if hit(a, "giftlive", 226, 306, 258, 68, 0.78) and hit(
        a, "giftlive", 285, 1083, 145, 32, 0.75
    ):
        return "领取遗赠", 354, 1100
    if hit(a, "store", 35, 167, 131, 49):
        return "退出商店", 65, 65
    if hit(a, "lamp", 34, 161, 125, 51):
        return "退出生祭灯", 65, 65
    if (
        hit(a, "special", 224, 741, 272, 29, 0.78)
        and c.matchTemplate(
            a[1170:1260, 90:300], ref("giveup"), c.TM_CCOEFF_NORMED
        ).max()
        > 0.78
    ):
        return "传音壁直接放弃", 195, 1214
    if (
        a[380:550, 200:520].mean() > 30
        and hit(a, "skytest", 34, 150, 156, 50, 0.73)
        and hit(a, "skytest", 260, 952, 200, 33, 0.7)
    ):
        return "幻境", 360, 525
    if hit(a, "done", 277, 160, 162, 72) and hit(a, "done", 453, 1026, 120, 41):
        return "结算", 512, 1048
    if hit(a, "whale", 52, 875, 121, 49) and hit(a, "whale", 535, 1030, 78, 77):
        return "鲸骨归墟", 567, 1075
    if hit(a, "new", 389, 1120, 136, 35) and hit(a, "new", 38, 164, 50, 285):
        return "选关", 453, 1134
    if hit(a, "open", 210, 577, 302, 27) and hit(a, "open", 452, 725, 72, 32):
        return "确认驭时器", 480, 742
    if hit(a, "enter", 291, 1171, 146, 33) and hit(a, "enter", 221, 344, 270, 29):
        return "默认驭时器", 356, 1190
    if hit(a, "lampback", 192, 562, 321, 32, 0.91):
        return "确认退出生祭灯或助祭台", 483, 742
    if hit(a, "back", 196, 562, 317, 29):
        return "跳过助祭", 483, 742
    if hit(a, "node", 37, 159, 131, 47):
        return "退出助祭", 65, 65
    if hit(a, "result", 103, 561, 484, 33):
        return "确认通关", 485, 740
    if hit(a, "round", 310, 1116, 95, 34) and (
        hit(a, "round", 300, 861, 120, 32)
        or hit(a, "eventwin", 406, 527, 131, 136, 0.77)
    ):
        return "胜利", 360, 1130
    if hit(a, "fight", 302, 1160, 119, 32):
        return "开始战斗", 358, 1174
    if hit(a, "after", 276, 166, 165, 44) and hit(a, "after", 444, 1185, 115, 32):
        return "著录", 505, 1200
    if hit(a, "mirror", 293, 166, 134, 43) or hit(a, "plus", 232, 161, 252, 52):
        if (
            a[1082:1113, 403:447, 2].astype(float).mean()
            - a[1082:1113, 403:447, 0].mean()
            < 30
        ):
            return "选择加成", 493 if hit(a, "mirror", 293, 166, 134, 43) else 210, 610
        return "确认加成", 355, 1098
    if hit(a, "bonus", 263, 1033, 188, 32) or hit(a, "first", 280, 1036, 164, 28):
        return "决策", 360, 1049
    if (
        hit(a, "next", 211, 170, 290, 63, 0.78)
        or hit(a, "divine2", 289, 1001, 137, 31)
        or hit(a, "boss", 292, 1002, 135, 28)
    ):
        return "事件奖励", 350, 1017
    if hit(a, "map", 260, 956, 201, 29, 0.72) and hit(a, "map", 24, 153, 248, 49, 0.74):
        labels = [
            "终点",
            "首领",
            "遗赠",
            "助祭台",
            "占验",
            "占验",
            "商店",
            "迷雾",
            "照影壁",
            "护陵兽",
            "镇墓俑",
            "天通幻境",
            "生祭灯",
            "最终首领",
        ]
        routes = [
            ("settle2", 360),
            ("bossmap", 360),
            ("newfork", 199),
            ("map", 360),
            ("divined", 197),
            ("testmap", 585),
            ("potential", 360),
            ("path3", 535),
            ("choice", 199),
            ("skip", 360),
            ("choice", 540),
            ("fork", 360),
            ("lampmap", 542),
            ("lastmap", 360),
        ]
        votes = {}
        for i, (n, x) in enumerate(routes):
            b = ref(n)[512:635, x - 64 : x + 64]
            s = c.matchTemplate(a[488:655], b, c.TM_CCOEFF_NORMED)
            for u in (124, 199, 360, 539, 594):
                if (i < 2 or n == "lastmap") and u != 360:
                    continue
                score = s[:, u - 79 : u - 49].max()
                if (
                    score < 0.68
                    or np.sum(a[460:608, u - 100 : u + 100].min(axis=2) > 224) < 420
                ):
                    continue
                if n == "lastmap":
                    return "最终首领", 360, 546
                votes[u] = max(votes.get(u, (0, 0)), (score, -i))
        if votes:
            # Rank reachable nodes independently of template ordering.
            i, u = min(
                ((-v[1], u) for u, v in votes.items()),
                key=lambda pair: route_priority(labels[pair[0]]),
            )
            return labels[i], u, 546


def signature(name, frame):
    if name == "著录":
        # Card illustrations and descriptions, excluding the pulsing frame.
        return c.resize(frame[385:730, 65:655], (148, 86), interpolation=c.INTER_AREA)
    if name in ("激活强化", "事件奖励", "决策", "幻境"):
        return c.resize(frame[360:810, 130:590], (115, 112), interpolation=c.INTER_AREA)
    return None


def unchanged(previous, current):
    if current is None or previous is None:
        return True
    return np.mean(c.absdiff(previous, current).max(axis=2) > 28) < 0.045


@AgentServer.custom_action("WhaleFarm")
class WhaleFarm(CustomAction):
    def run(self, context, argv):
        tasker = context.tasker
        ctl = tasker.controller
        node = context.get_node_data(argv.node_name) or {}
        value = str(node.get("attach", {}).get("rounds", 1)).strip()
        if (
            not value.isascii()
            or not value.isdigit()
            or len(value) > 9
            or int(value) < 1
        ):
            return False
        rounds = int(value)
        last = prev = None
        count = repeat = streak = 0
        start = time.monotonic()
        for i in range(300 * rounds):
            if tasker.stopping:
                return False
            frame = ctl.post_screencap().wait().get()
            if frame is None or frame.shape != (1280, 720, 3):
                return False
            q = choose(frame, last)
            if not q:
                if time.monotonic() - start > (75 if last == "开始战斗" else 15):
                    print("WhaleFarm 未识别", last, flush=True)
                    return False
                time.sleep(0.6)
                continue
            n, x, y = q
            print(time.strftime("%H:%M:%S"), i, n, x, y, flush=True)
            if n == "结算":
                if last == "确认通关":
                    count += 1
                    if count >= rounds:
                        return True
                elif i:
                    return False
            current = signature(n, frame)
            streak = streak + 1 if n == last else 1
            repeat = repeat + 1 if n == last and unchanged(prev, current) else 0
            if repeat >= 2 or streak > 10 or tasker.stopping:
                return False
            if n == "著录" and argv.node_name == "重楼-智能刷取":
                selection = context.run_task("重楼-智能著录")
                if not selection or not selection.status.succeeded:
                    return False
            elif not ctl.post_click(int(x), int(y)).wait().succeeded:
                return False
            prev, last = current, n
            start = time.monotonic()
            delay = (
                8
                if n == "开始战斗"
                else 1.6
                if n in ("激活强化", "事件奖励", "决策")
                else 2.3
            )
            while time.monotonic() - start < delay:
                if tasker.stopping:
                    return False
                time.sleep(0.1)
        return False
