"""Offline collection decisions. Never open a real controller."""

import importlib
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

from maa.agent.agent_server import AgentServer

ROOT = Path(__file__).resolve().parents[2]
pkg = types.ModuleType("offline_collection")
pkg.__path__ = [str(ROOT / "agent/custom/action")]
with (
    patch.dict(sys.modules, {pkg.__name__: pkg}),
    patch.object(AgentServer, "custom_action", lambda name: lambda cls: cls),
):
    actions = importlib.import_module("offline_collection.chonglou_collect")
    books = importlib.import_module("offline_collection.chonglou_books")


class CollectionTest(unittest.TestCase):
    def test_interface(self):
        interface = json.loads((ROOT / "assets/interface.json").read_text())
        opts = interface["option"]
        modes = opts["重楼-运行模式"]["cases"]
        self.assertEqual(len(modes), 4)
        self.assertEqual(
            modes[0]["pipeline_override"]["重楼-任务"]["next"], ["WhaleFarm"]
        )
        self.assertEqual(modes[0]["option"], ["鲸骨归墟-刷取次数"])
        for mode in modes[1:3]:
            for key in mode["option"]:
                self.assertIn(key, opts)
        levels = opts["重楼-挑战难度"]["cases"]
        self.assertEqual(
            [
                len(opts[k["option"][0]]["cases"]) if "option" in k else 1
                for k in levels
            ],
            [1, 2, 4, 1],
        )

    def test_challenge_rounds(self):
        ui = Mock()
        params = dict(mode="challenge", rounds=3, target="auto", stop=True)
        actions.Collection.collect(ui, params)
        ui.atlas.assert_not_called()
        self.assertEqual(ui.home.call_count, 4)
        self.assertEqual(ui.play.call_count, 3)
        ui.play.assert_called_with(params, "")

    def test_challenge_battle_failure(self):
        ui = Mock()
        ui.text.return_value = "挑战失败"
        with (
            patch.object(actions, "choose", side_effect=[("开始战斗", 1, 2), None]),
            patch.object(actions, "signature", return_value=None),
            patch.object(actions, "time") as clock,
        ):
            clock.monotonic.side_effect = [0, 1, 9]
            with self.assertRaisesRegex(actions.Stop, "战斗失败"):
                actions.Collection.play(ui, dict(mode="challenge", shop="skip"), "")
        ui.tap.assert_called_once_with(1, 2, 8)

    def test_part(self):
        rows = [(96, 231, "魂瓶倾夜"), (39, 974, "魂瓶倾夜·肆"), (566, 1023, "挑战")]
        self.assertEqual(actions.part_button(rows, 2, 4), (566, 1023))
        with self.assertRaises(actions.Stop):
            actions.part_button(rows, 2, 3)
        with self.assertRaises(actions.Stop):
            actions.part_button(rows[:-1], 2, 4)

    def test_auto(self):
        levels = dict.fromkeys(books.BAR, 16)
        self.assertEqual(actions.atlas_target(levels), "")
        levels["候气成律"] = 10
        self.assertEqual(actions.atlas_target(levels), "候气成律")
        with self.assertRaises(actions.Stop):
            actions.atlas_target({})

    def test_shop(self):
        rows = [
            (138, 633, "决荡"),
            (151, 801, "600"),
            (360, 631, "灼天"),
            (372, 801, "300"),
            (582, 632, "溃围"),
            (596, 801, "300"),
            (586, 599, "售罄"),
        ]
        self.assertEqual([v[0] for v in actions.goods(rows, 630)], ["决荡", "灼天"])
        levels = dict.fromkeys(books.BAR, 4)
        items = [("雨毒", 600, 580, 575), ("雩祀", 1500, 140, 575)]
        self.assertEqual(actions.purchase(items, levels, "候气成律", 1800)[1], "雨毒")
        self.assertIsNone(actions.purchase(items, levels, "候气成律", 500))

    def test_second_refresh(self):
        score = (False, 0, False, 1)
        text = "剩余次数：1/2消耗：100刷新确认选择"
        for mode, used, expected in [
            ("twice", {"paid"}, "second"),
            ("twice", set(), None),
            ("paid", {"paid"}, None),
            ("twice", {"paid", "second"}, None),
        ]:
            self.assertEqual(
                books.refresh_kind(mode, text, score, True, used), expected
            )
        self.assertIsNone(
            books.refresh_kind(
                "twice", text.replace("1/2", "0/2"), score, True, {"paid"}
            )
        )
