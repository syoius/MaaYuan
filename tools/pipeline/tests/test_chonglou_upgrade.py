"""Replay the upgrade dialog with a mock controller. No device or game required."""

import json
import os
from pathlib import Path
import tempfile
import unittest

import cv2
from maa.controller import CustomController
from maa.resource import Resource
from maa.tasker import LoggingLevelEnum, Tasker


RESOURCES = Path(__file__).resolve().parents[3] / "assets/resource"
DIALOG = "重楼事件-选择升级方案"
PICK = "重楼事件-选取升级奖励"
CONFIRM = "重楼事件-确认升级方案"
SCREENS = os.environ.get("MAAYUAN_UPGRADE_SCREENS")


def load(locale, name):
    path = RESOURCES / locale / "pipeline/sp/chonglou" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


class UpgradeTests(unittest.TestCase):
    def test_entry_points(self):
        for locale in ("base", "zh_tw"):
            for file, node in (("nav", "重楼刷取"), ("buff", "著录-确认选择")):
                with self.subTest(locale=locale, node=node):
                    choices = load(locale, file)[node]["next"]
                    self.assertLess(choices.index(DIALOG), choices.index("[JumpBack]重楼事件-激活著录强化"))

    def test_dialog_title(self):
        for locale in ("base", "zh_tw"):
            nodes = load(locale, "utils")
            self.assertEqual(nodes[DIALOG]["next"], [CONFIRM, PICK])
            params = nodes[DIALOG]["recognition"]["param"]
            for title in ("选择升级方案", "選擇升級方案", "馭時器升級", "驭时器升级", "选择祝福"):
                text = title
                for old, new in params["replace"]:
                    text = text.replace(old, new)
                with self.subTest(locale=locale, title=title):
                    if title.endswith("方案"):
                        self.assertRegex(text, params["expected"])
                    else:
                        self.assertNotRegex(text, params["expected"])


class Replay(CustomController):
    def __init__(self, image, selected):
        super().__init__()
        self.image = image
        self.selected = selected
        self.clicks = []

    def connect(self):
        return True

    def request_uuid(self):
        return "chonglou-upgrade-replay"

    def get_features(self):
        return 0

    def screencap(self):
        return self.image

    def click(self, x, y):
        self.clicks.append((x, y))
        if 366 <= x < 638 and 325 <= y < 455:
            self.image = self.selected
        return True


@unittest.skipUnless(SCREENS, "Set MAAYUAN_UPGRADE_SCREENS to a directory with empty.png, selected.png, result.png")
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Tasker.set_stdout_level(LoggingLevelEnum.Off)
        Tasker.set_log_dir(Path(tempfile.gettempdir()) / "maayuan-upgrade-tests")
        cls.resource = Resource()
        bundle = Path(os.environ.get("MAAYUAN_RESOURCES", RESOURCES)) / "zh_tw"
        if not (bundle / "model/ocr/rec.onnx").is_file():
            raise unittest.SkipTest("Point MAAYUAN_RESOURCES to the installed resource directory")
        assert cls.resource.post_bundle(bundle).wait().status.succeeded

    def replay(self, screen):
        def read(name):
            image = cv2.imread(str(Path(SCREENS) / f"{name}.png"))
            self.assertIsNotNone(image)
            return cv2.resize(image, (720, 1280))

        controller = Replay(read(screen), read("selected"))
        self.assertTrue(controller.post_connection().wait().status.succeeded)
        tasker = Tasker()
        self.assertTrue(tasker.bind(self.resource, controller))
        nodes = load("zh_tw", "utils")
        overrides = {name: nodes[name] for name in (DIALOG, PICK, CONFIRM)}
        for node in overrides.values():
            node.update(pre_delay=0, post_delay=0, timeout=1000, on_error=[])
        overrides[CONFIRM]["next"] = []
        result = tasker.post_task(DIALOG, overrides).wait().get()
        self.assertEqual(result.status.succeeded, screen != "result")
        return controller.clicks

    def test_unselected(self):
        reward, confirm = self.replay("empty")
        self.assertTrue(366 <= reward[0] < 638 and 325 <= reward[1] < 455)
        self.assertTrue(250 <= confirm[0] < 446 and 1050 <= confirm[1] < 1150)

    def test_selected(self):
        (confirm,) = self.replay("selected")
        self.assertTrue(250 <= confirm[0] < 446 and 1050 <= confirm[1] < 1150)

    def test_result(self):
        self.assertEqual(self.replay("result"), [])


if __name__ == "__main__":
    unittest.main()
