"""Offline checks for the unified activity's book choices."""

from pathlib import Path
import runpy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

books = NS(
    **runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "custom/action/chonglou_books.py")
    )
)


class BookTest(unittest.TestCase):
    def test_ranks(self):
        self.assertEqual(len(books.BOOKS), 56)
        for group in books.RANKS.values():
            self.assertEqual(len(set(group)), 16)
        score = books.priority
        self.assertGreater(score("起蛰", {}, ""), score("恩泽", {}, ""))
        self.assertGreater(score("囚斗", {}, ""), score("起蛰", {}, ""))
        self.assertGreater(score("余萤", {}, "余萤"), score("气朔", {}, "余萤"))
        for n in (4, 9, 15):
            self.assertGreater(
                score("雾集", {"候气成律": n}, ""), score("气朔", {}, "")
            )
        self.assertEqual(score("囚斗", {"习风祈雨": 16}, "")[3], 1)

    def test_layout(self):
        self.assertEqual(books.read_cards([(130, "见厉"), (590, "垂荒")]), {})
        self.assertEqual(books.read_cards([(245, "未知"), (475, "垂荒")]), {})
        self.assertEqual(books.read_cards([(245, "见厉"), (475, "垂荒")])[245], "见历")
        self.assertEqual(
            books.read_progress([(272, "9/10"), (102, "19/16")]), {"候气成律": 9}
        )

    def test_refresh(self):
        free = "刷新剩余免费次数：1/1"
        paid = "剩余次数：2/2刷新消耗50"
        low = books.priority("岚风", {}, "")
        for mode, footer, complete, used, expected in [
            ("free", free, True, set(), "free"),
            ("off", free, True, set(), None),
            ("free", paid, True, set(), None),
            ("paid", paid, False, set(), None),
            ("paid", paid, True, {"paid"}, None),
            ("paid", paid + "0", True, set(), None),
            ("paid", paid, True, {"free"}, "paid"),
        ]:
            self.assertEqual(
                books.refresh_kind(mode, footer, low, complete, used), expected
            )
        for name in ("气朔", "炎霭", "起蛰"):
            self.assertIsNone(
                books.refresh_kind(
                    "paid", paid, books.priority(name, {}, ""), True, set()
                )
            )

    def test_paid_confirmation(self):
        for cost, expected in [("消耗100", False), ("消耗50", True)]:
            ctx = Mock()
            ctx.tasker.stopping = False
            ctx.get_node_data.return_value = {"attach": {"refresh": "paid"}}
            ctl = ctx.tasker.controller
            ctl.post_screencap.return_value.wait.return_value.get.return_value = (
                np.full((1280, 720, 3), 200, np.uint8)
            )
            clicks = []

            def click(x, y):
                clicks.append((x, y))
                return NS(wait=lambda: NS(succeeded=True))

            ctl.post_click.side_effect = click

            def read(key, frame, override):
                y = override[key]["recognition"]["param"]["roi"][1]
                rows = {
                    120: "选择著录",
                    1140: "剩余次数：2/2刷新消耗50确认选择",
                    470: [(245, "气朔" if len(clicks) > 1 else "岚风"), (475, "雾集")],
                    1067: [(102 + i * 170, "1/5") for i in range(4)],
                    50: "100",
                    505: "是否确认刷新当前著录",
                    648: cost,
                    706: "确定",
                }[y]
                if isinstance(rows, str):
                    rows = [(0, rows)]
                return NS(
                    hit=True,
                    filtered_results=[NS(box=(x, 0, 0, 0), text=s) for x, s in rows],
                )

            ctx.run_recognition.side_effect = read
            with patch("time.sleep"):
                self.assertEqual(
                    books.ChonglouBooks().run(ctx, NS(node_name="重楼-智能著录")),
                    expected,
                )
            self.assertEqual(
                clicks, [(200, 1200)] + ([(485, 742), (505, 1200)] if expected else [])
            )
