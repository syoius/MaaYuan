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
        for key in ("重楼-著录倾向", "重楼-著录刷新"):
            self.assertNotIn(key, modes[2]["option"])
            self.assertIn(key, modes[1]["option"])
        self.assertIn("重楼-著录刷新", modes[3]["option"])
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

    def test_seal_portal(self):
        template = actions.ref("fork")
        for x in (124, 199, 360, 539, 594):
            frame = actions.np.zeros_like(template)
            frame[606:635, x - 57 : x + 57] = template[606:635, 303:417]
            self.assertEqual(actions.seal_portal(frame), x)
            frame[:] = frame[:, :, :1]
            self.assertIsNone(actions.seal_portal(frame))
            self.assertEqual(actions.seal_route(frame, None, [])[0], "幻境不可达")
        self.assertIsNone(actions.seal_portal(actions.ref("choice")))

    def test_next_portal(self):
        frame = actions.np.zeros_like(actions.ref("fork"))
        frame[330:359, 483:597] = actions.ref("fork")[606:635, 303:417]
        left, right = ("护陵兽", 199, 546), ("护陵兽", 539, 546)
        self.assertEqual(actions.seal_route(frame, left, [left, right]), right)
        self.assertEqual(actions.seal_route(frame, left, [left]), left)
        frame[606:635, 143:257] = actions.ref("fork")[606:635, 303:417]
        self.assertEqual(actions.seal_route(frame, left, [left, right])[0], "天通幻境")

    def test_seal_returns_after_portal(self):
        ui = Mock()
        ui.text.return_value = ""
        wall = ("传音壁直接放弃", 195, 1214)
        steps = [wall, None, wall, None, wall, ("首领", 360, 546)]
        with (
            patch.object(actions, "choose", side_effect=steps),
            patch.object(
                actions, "hit", side_effect=lambda a, name, *args: name == "map"
            ),
            patch.object(actions, "signature", return_value=None),
        ):
            actions.Collection.play(ui, dict(mode="seal", shop="skip"), "")
        self.assertEqual(ui.tap.call_count, 2)
        ui.equip_first.assert_called_once()
        ui.settle.assert_called_once()

    def test_first_available(self):
        ui = Mock()
        ui.text.side_effect = ["是否确认选择庞羲获得祝福", "确定", ""]
        with (
            patch.object(actions, "hit", side_effect=[True, True, True, True, False]),
            patch.object(
                actions, "selected_card", side_effect=[False, False, False, True]
            ),
        ):
            actions.Collection.equip_first(ui, Mock())
        self.assertEqual(
            [v.args[:2] for v in ui.tap.call_args_list],
            [(98, 868), (228, 868), (513, 1216), (483, 741)],
        )

    def test_return_button(self):
        frame = actions.ref("done").copy()
        self.assertEqual(actions.return_button(frame), (513, 1046))
        button = frame[1026:1067, 453:573].copy()
        frame[1000:1100] = 0
        self.assertIsNone(actions.return_button(frame))
        frame[1026:1067, 293:413] = button
        self.assertEqual(actions.return_button(frame), (353, 1046))

    def test_seal_blocked(self):
        ui = Mock()
        frame = actions.ref("fork").copy()
        frame[:] = frame[:, :, :1]
        ui.capture.return_value = frame
        with (
            patch.object(actions, "choose", return_value=("护陵兽", 199, 546)),
            patch.object(actions, "hit", return_value=True),
        ):
            actions.Collection.play(ui, dict(mode="seal", shop="skip"), "")
        ui.tap.assert_not_called()
        ui.settle.assert_called_once()
        self.assertEqual(ui.capture.call_count, 2)

    def test_retry_settle(self):
        ui = Mock()
        route = actions.ref("map")
        dialog = actions.np.zeros_like(route)
        ui.capture.side_effect = [route] * 4 + [dialog, dialog, actions.ref("done")]
        ui.text.side_effect = ["本次挑战尚未结束", "直接结算", "是否结算", "确定"]
        actions.Collection.settle(ui)
        self.assertEqual(
            [v.args[:2] for v in ui.tap.call_args_list],
            [(65, 65), (65, 65), (485, 741), (485, 741)],
        )

    def test_settle_late_dialog(self):
        ui = Mock()
        route = actions.ref("map")
        ui.capture.side_effect = [
            route,
            route,
            route,
            actions.np.zeros_like(route),
            actions.ref("done"),
        ]
        ui.text.side_effect = ["挑战尚未结束", "直接结算"]
        actions.Collection.settle(ui)
        self.assertEqual(
            [v.args[:2] for v in ui.tap.call_args_list], [(65, 65), (485, 741)]
        )

    def test_settle_stuck(self):
        ui = Mock()
        ui.capture.return_value = actions.ref("map")
        with self.assertRaisesRegex(actions.Stop, "重试三次"):
            actions.Collection.settle(ui)
        self.assertEqual(ui.tap.call_count, 4)
        self.assertTrue(all(v.args[:2] == (65, 65) for v in ui.tap.call_args_list))

    def test_unknown_settle_screen(self):
        ui = Mock()
        ui.capture.return_value = actions.np.zeros_like(actions.ref("map"))
        ui.text.return_value = ""
        with self.assertRaises(actions.Stop):
            actions.Collection.settle(ui)
        ui.tap.assert_not_called()

    def test_seal_direct_book(self):
        ui = Mock()
        page = actions.ref("after")
        self.assertEqual(actions.choose(page), ("著录", 505, 1200))
        ui.capture.side_effect = [page, actions.Stop("end")]
        with self.assertRaisesRegex(actions.Stop, "end"):
            actions.Collection.play(ui, dict(mode="seal", shop="skip"), "习风祈雨")
        ui.tap.assert_called_once_with(505, 1200, 2.3)
        ui.task.assert_not_called()
        ui.ctx.get_node_data.assert_not_called()

    def test_seal_no_book_atlas(self):
        ui = Mock()
        params = dict(mode="seal", target="auto", stop=True, rounds=1)
        ui.atlas.return_value = (False, "")
        actions.Collection.collect(ui, params)
        ui.atlas.assert_called_once_with(False, False)
        ui.play.assert_called_once_with(params, "")

    def test_other_modes_keep_smart_books(self):
        for mode in ("book", "challenge"):
            ui = Mock()
            ui.ctx.get_node_data.return_value = {"attach": {"refresh": "free"}}
            ui.capture.side_effect = [actions.ref("after"), actions.Stop("end")]
            with self.assertRaisesRegex(actions.Stop, "end"):
                actions.Collection.play(ui, dict(mode=mode, shop="skip"), "习风祈雨")
            self.assertEqual(ui.task.call_args.args[0], "重楼-智能著录")
            ui.tap.assert_not_called()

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
