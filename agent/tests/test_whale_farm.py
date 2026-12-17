"""Exercise round limits and stop handling without a device."""

from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class WhaleFarmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        module = Path(__file__).resolve().parents[1] / "custom/action/whale_farm.py"
        cls.action = runpy.run_path(str(module))["WhaleFarm"]()

    def test_jade_limit_requires_warning_and_confirm(self):
        helpers = self.action.run.__globals__
        choose = helpers["choose"]
        warning = helpers["ref"]("jade_limit")
        expected = ("确认玉璧残片上限", 485, 742)
        self.assertEqual(choose(warning), expected)
        self.assertEqual(choose(warning, "鲸骨归墟"), expected)
        self.assertNotEqual(choose(warning, "商店"), expected)
        for rows in (slice(548, 607), slice(722, 765)):
            partial = warning.copy()
            partial[rows] = 0
            self.assertIsNone(choose(partial))

    def simulate(self, rounds, screens, stopping=False):
        ctl = Mock()
        ctl.post_screencap.return_value.wait.return_value.get.return_value.shape = (
            1280,
            720,
            3,
        )
        tasker = SimpleNamespace(controller=ctl, stopping=stopping)
        context = SimpleNamespace(
            tasker=tasker, get_node_data=lambda _: {"attach": {"rounds": rounds}}
        )
        clock = Mock()
        clock.monotonic.side_effect = iter(range(0, 10000, 10))
        choose = Mock(side_effect=[(name, 1, 2) for name in screens])
        with patch.dict(self.action.run.__globals__, time=clock, choose=choose):
            ok = self.action.run(context, SimpleNamespace(node_name="WhaleFarm"))
        return ok, ctl.post_click.call_count

    def test_resume_and_stop_on_last_settlement(self):
        screens = ["结算", "选关", "确认通关", "结算", "选关", "确认通关", "结算"]
        self.assertEqual(self.simulate("2", screens), (True, 6))

    def test_no_click_after_stop_or_invalid_count(self):
        self.assertEqual(self.simulate("1", [], True), (False, 0))
        for value in ("0", "-1", "abc", ""):
            self.assertEqual(self.simulate(value, []), (False, 0))

    def test_unexpected_settlement(self):
        self.assertEqual(self.simulate("1", ["选关", "结算"]), (False, 1))
