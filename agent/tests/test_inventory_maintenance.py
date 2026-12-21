"""Native Pipeline replay. Only game frames, bag contents and HTTP are simulated."""

import gc
import io
import json
import shutil
import sys
import tempfile
import time
import unittest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from uuid import uuid4

import numpy as np
from maa.controller import CustomController
from maa.custom_action import CustomAction
from maa.library import Library
from maa.resource import Resource
from maa.tasker import LoggingLevelEnum, Tasker

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent"))

from custom.action import fixed_reward_reporting as fixed  # noqa: E402
from custom.action import inventory_maintenance as task  # noqa: E402
from custom.action import inventory_reporting as inv  # noqa: E402
from custom.action import paged_item_recognition as bag  # noqa: E402
from custom.action.general import NodeOverride, ResetCount, SubTask  # noqa: E402

UI = json.loads((ROOT / "assets/interface.json").read_text("utf-8"))
PRESET = next(row for row in UI["task"] if row["entry"] == task.ENTRY)
SCAN = "背包识别-已在养成页-道具"
OLD = datetime(2026, 1, 1, tzinfo=timezone.utc)
ACCOUNT = inv.BoundAccount("acc_test", "main")
BASE_URL = "https://example.test"
BASE = {"wind_fire_enabled": True, "wind_fire_sets": 1}
XP = {"experience_enabled": True, "experience_target": 2386300}
WIND = task.targets(BASE, task.training_options(ROOT))["风火历练"]
DEFICIT = {**WIND, "cuishan": 500, "jinsishan": 1360}


def stock(counts, at):
    items = [dict(entity_type="item", item_id=k, count=n) for k, n in counts.items()]
    return inv.build_exchange_document(items, uuid4().hex, at, at, "背包-道具", "stock_snapshot", "listed", None)


def snapshot(path, counts=DEFICIT, *, at=OLD, device=None, scope="listed"):
    doc = stock(counts, at.isoformat())
    doc["records"][0]["snapshot_scope"] = scope
    inv.append_inventory_report(path, doc, inv.LOCAL_ONLY_MODE, device_scope=device)


def json_response(data):
    response = io.BytesIO(json.dumps({"statusCode": 200, "data": data}).encode())
    response.getcode = lambda: 200
    return response


def match(slot, value):
    param = dict(roi=[slot * 10, 0, 5, 5], lower=[value] * 3, upper=[value] * 3, count=25)
    return {"type": "ColorMatch", "param": param}


real_plan = task.plan_override


class Game(CustomController):
    energy, limit, count, wanted = 20, 7, 1, 1
    settles, result, stuck = True, False, False
    label = ""

    def __init__(self, profile="test"):
        self.submitted, self.scans, self.stages = [], [], []
        self.locked, self.quota, self.scan = set(), set(), {}
        self.auth = dict(base_url=BASE_URL, token="", mode=inv.LOCAL_ONLY_MODE, inventory_report_filename=profile)
        super().__init__()

    def connect(self):
        return True

    def get_features(self):
        return 0

    def request_uuid(self):
        return "test-device"

    def screencap(self):
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        flags = (self.count, self.count > self.energy, self.count > self.wanted, self.result, self.label in self.quota)
        for i, value in enumerate(flags):
            frame[:5, i * 10 : i * 10 + 5] = int(value)
        return frame

    def click(self, x, y):
        if x == 10:
            self.count, self.result = self.limit, False
        elif x == 20:
            self.count = max(1, self.count - int(not self.stuck))
        elif x == 30:
            self.submitted.append(self.count)
            self.energy -= self.count
            self.result = self.settles
        else:
            raise AssertionError((x, y))
        return True

    def stage(self, kind, wanted, state, patch):
        stage = state["stage"]
        self.stages.append(stage)
        self.wanted, self.label = wanted, state["label"]
        nodes = real_plan(kind, wanted, state, patch)
        nodes["库存保持-超过计划"]["recognition"] = match(2, 1)
        nodes[f"找到{kind}历练具体层数"]["recognition"] = match(5, 1) if stage in self.locked else {"type": "DirectHit"}
        return nodes


class Bag(CustomAction):
    def run(self, context, argv):
        self.game.scans.append(json.loads(argv.custom_action_param)["snapshot_list"])
        if not self.game.scan:
            return False
        settings = inv.read_upload_settings(context)
        path = inv.resolve_inventory_report_destination(
            "StockReport.txt", settings.report_filename, task.REPO_ROOT, filename_prefix="StockReport"
        )
        doc = stock(self.game.scan, datetime.now(timezone.utc).isoformat())
        inv.save_inventory_report(context, settings, path, doc, inv.LOCAL_ONLY_MODE)
        return True


def maintenance_pipeline(lang):
    path = ROOT / "assets/resource" / lang / "pipeline/daily/inventory-maintenance.json"
    return json.loads(path.read_text("utf-8"))


def replay_overrides(lang):
    overrides = deepcopy(PRESET["pipeline_override"])

    def set_node(name, **fields):
        overrides.setdefault(name, {}).update(fields)

    def click(x):
        return {"type": "Click", "param": {"target": [x, 30, 1, 1]}}

    hit = {"type": "DirectHit"}
    names = ["背包识别-已在背包页", "背包识别-点击养成页", "背包识别-已在物品页", "已在界面-左半屏"]
    for kind in ("经验", "修为"):
        names.extend([f"刷{kind}历练启动", f"选择你的{kind}历练", f"进入{kind}历练扫荡界面"])
        set_node(f"找到{kind}历练具体层数", action={"type": "DoNothing"})
    for name in names + [f"进入你的{label}历练" for label in ("风火", "地水", "阴阳", "经验")]:
        set_node(name, recognition=hit, action={"type": "DoNothing"})
    for name in ("背包识别-关闭物品过期弹窗", "体力不足check", "下滑-密探列表-两行"):
        set_node(name, enabled=False)
    set_node(SCAN, recognition=hit)
    set_node("历练扫荡-自适应次数检测", recognition=hit, action=click(10))
    set_node("库存保持-超过计划", action=click(20))
    both = [{"recognition": match(i, 1)} for i in (0, 1)]
    set_node("库存保持-一次也不足", recognition={"type": "And", "param": {"all_of": both}})
    set_node(task.RED, recognition=match(1, 1), action=click(20))
    for i in range(1, 7):
        set_node(task.COUNTER + str(i), recognition=match(0, i))
    set_node(task.START, recognition=hit, action=click(30))
    set_node("历练扫荡-固定奖励上报", recognition=match(3, 1))
    set_node("历练次数不足check", recognition=match(4, 1))
    for name in ("背包识别-start", "返回主界面左半屏", *maintenance_pipeline(lang)):
        set_node(name)
    for node in overrides.values():
        node.update(pre_delay=0, post_delay=0, post_wait_freezes=0, rate_limit=1, timeout=100)
    return overrides


class MaintenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # This replay hosts the callbacks inside the native Tasker.
        cls.enterClassContext(patch.object(Library, "is_agent_server", return_value=False))
        cls.addClassCleanup(gc.collect)
        cls.resources = {}
        cls.addClassCleanup(cls.resources.clear)
        Tasker.set_log_dir(Path(tempfile.gettempdir()) / "maayuan-maintenance-tests")
        Tasker.set_stdout_level(LoggingLevelEnum.Off)
        for config in UI["resource"]:
            resource = Resource()
            for folder in config["path"]:
                if not resource.post_bundle(ROOT / "assets" / folder).wait().status.succeeded:
                    raise AssertionError("resource failed: " + folder)
            for action in (task.InventoryMaintenance, fixed.FixedRewardReporting, ResetCount, SubTask, NodeOverride):
                resource.register_custom_action(action.__name__, action())
            cls.resources[Path(config["path"][0]).name] = resource

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "StockReport-test.txt"
        shutil.copyfile(ROOT / "assets/interface.json", self.root / "interface.json")
        self.game = Game()
        for module in (task, bag):
            self.enterContext(patch.object(module, "REPO_ROOT", self.root))

    def run_task(self, lang="base", success=True, **options):
        resource, game, scanner = self.resources[lang], self.game, Bag()
        scanner.game = game
        resource.register_custom_action("PagedItemRecognition", scanner)
        engine = Tasker()
        self.assertTrue(game.post_connection().wait().status.succeeded and engine.bind(resource, game))
        overrides = replay_overrides(lang)
        overrides[task.ENTRY]["attach"] = BASE | options
        overrides[inv.AUTH_NODE_NAME] = {"attach": game.auth}
        with patch.object(task, "plan_override", game.stage):
            job = engine.post_task(task.ENTRY, overrides)
            end = time.monotonic() + 6
            while not job.status.done and time.monotonic() < end:
                time.sleep(0.005)
            if not job.status.done:
                engine.post_stop().wait()
                self.fail("库存保持未结束")
            del scanner.game
            self.assertEqual(job.status.succeeded, success, [n.name for n in job.get().nodes])

    def test_locale_pipelines_match(self):
        self.assertEqual(maintenance_pipeline("base"), maintenance_pipeline("zh_tw"))

    def test_native_presets_and_shared_material_drops(self):
        options, ui = UI["option"], PRESET
        self.assertFalse(ui["default_check"])
        self.assertTrue(all("连接码" in res["option"] for res in UI["resource"]))
        switches = [options[key] for key in ui["option"] if options[key].get("icon")]
        self.assertEqual(len(switches), 4)
        for resource in self.resources.values():
            node = resource.get_node_data(task.ENTRY)
            self.assertEqual(node["action"]["param"]["custom_action"], "InventoryMaintenance")
            config = node["attach"].copy()
            self.assertFalse(task.targets(config, task.training_options(self.root)))
            self.assertFalse(task.targets({**config, "wind_fire_sets": 1}, task.training_options(self.root)))
            for switch in switches:
                self.assertTrue((ROOT / "assets" / switch["icon"]).is_file())
                cases = {case["name"]: case for case in switch["cases"]}
                self.assertEqual(cases["Yes"]["option"], cases["No"]["option"])
                quantity = options[cases["Yes"]["option"][0]]["cases"]
                self.assertEqual(len(quantity), 3)
                for choice in (cases["Yes"], quantity[1]):
                    config.update(choice["pipeline_override"][task.ENTRY]["attach"])
            goals = task.targets(config, task.training_options(self.root))
            self.assertEqual(list(goals), ["风火历练", "地水历练", "阴阳历练", "经验历练"])
            self.assertEqual((goals["风火历练"]["cuishan"], goals["经验历练"]["经验"]), (1140, 4772600))
            self.assertEqual(task.gaps(goals["经验历练"], {"liutaobingshu": 478}), {})
            self.assertIsNone(task.gaps(goals["经验历练"], {"liutaobingshu": 477}))
        self.assertEqual(
            task.plan_batches({"c": 70, "j": 80}, {"六": {"c": 40, "j": 30}, "八": {"j": 45}}), [("六", 3)]
        )

    def exercise_hub(self, refused):
        token = uuid4().hex
        self.game.auth.update(mode=inv.AUTO_UPLOAD_MODE, token=token)
        entries = {k: {"count": n, "listed_baseline_at": OLD.isoformat()} for k, n in DEFICIT.items()}
        posts = []
        status_path = self.root / "DailyRewards-main-acc_test.txt"

        def respond(req, timeout):
            self.assertEqual(req.get_header("Authorization"), f"Bearer {token}")
            if req.full_url.endswith("/account"):
                return json_response({"id": ACCOUNT.id, "name": ACCOUNT.name})
            if req.full_url.endswith("/current?entity_type=item"):
                return json_response(
                    [dict(user_id="alice", account_id=ACCOUNT.id, entity_type="item", entries=entries)]
                )
            self.assertTrue(req.full_url.endswith("/import"))
            self.assertTrue(status_path.is_file(), "The durable TXT must precede the first POST")
            posts.append(req.data)
            if refused:
                raise HTTPError(req.full_url, 403, "forbidden", {}, io.BytesIO())
            if len(posts) == 1:
                for item in json.loads(req.data)["records"][0]["entries"]:
                    entries[item["id"]]["count"] += item["count"]
                raise HTTPError(req.full_url, 503, "response lost", {}, io.BytesIO())
            return json_response({"accepted": 0, "duplicates": 1})

        with patch("urllib.request.urlopen", side_effect=respond):
            self.run_task()
            self.run_task()
        self.assertEqual(self.game.submitted, [3])
        self.assertEqual(len(posts), 1 if refused else 2)
        self.assertEqual(len(set(posts)), 1)
        doc = json.loads(posts[0])["records"][0]
        self.assertIn(doc["record_id"], status_path.read_text("utf-8-sig"))
        self.assertNotIn(token, status_path.read_text("utf-8-sig"))
        self.assertEqual({e["id"]: e["count"] for e in doc["entries"]}, {"cuishan": 120, "jinsishan": 90})
        self.assertIn("自动上报失败" if refused else "自动上报成功", status_path.read_text("utf-8-sig"))

    def test_hub_lost_response_retries_identical_report(self):
        self.exercise_hub(refused=False)

    def test_write_refusal_keeps_manual_txt_without_posting_on_restart(self):
        self.exercise_hub(refused=True)

    def test_missing_token_never_uses_remembered_connection(self):
        remembered = self.root / "token.json"
        remembered.write_text(json.dumps({"token": "other-instance"}), encoding="utf-8")
        with (
            patch("custom.action.inventory_reporting.TOKEN_STORE_PATH", remembered),
            patch("urllib.request.urlopen") as http,
        ):
            self.game.auth["mode"] = inv.AUTO_UPLOAD_MODE
            self.run_task()
        http.assert_not_called()
        self.assertFalse(self.game.submitted)

    def test_partial_fallback_keeps_wind_counts_and_reads_only_this_scan(self):
        snapshot(self.path)
        self.game.scan = {"liutaobingshu": 239}
        self.run_task(**XP, scan_if_missing=True)
        self.assertEqual((self.game.scans, self.game.submitted), (["tab3-1"], [3]))
        self.game.scan = {}
        self.run_task(earth_water_enabled=True, earth_water_sets=1, scan_if_missing=True)
        self.assertEqual((self.game.scans, self.game.submitted), (["tab3-1"] * 2, [3]))

    def test_fallback_and_group_limit(self):
        snapshot(self.path, dict.fromkeys(task.BOOK_XP, 0))
        self.game.locked.add("绝境历练-最高")
        self.run_task(wind_fire_enabled=False, **XP)
        self.assertEqual(self.game.stages, ["绝境历练-最高", "鏖战历练"])
        self.assertEqual(self.game.submitted, [6])

    def test_affordable_count_and_ambiguity(self):
        for lang in ("base", "zh_tw"):
            for limit, energy, stuck, result in [
                (7, 20, False, [3]),
                (12, 1, False, [1]),
                (7, 0, False, []),
                (7, 20, True, []),
                (0, 20, False, []),
            ]:
                with self.subTest(lang=lang, limit=limit, energy=energy, stuck=stuck):
                    name = uuid4().hex
                    self.game = Game(name)
                    snapshot(self.root / f"StockReport-{name}.txt", DEFICIT)
                    self.game.limit, self.game.energy, self.game.stuck = limit, energy, stuck
                    self.run_task(lang, success=bool(limit and not stuck))
                    self.assertEqual(self.game.submitted, result)
                    self.assertEqual(self.game.stages, ["六"])

    def test_other_groups_continue_after_quota(self):
        self.game.scan = {**DEFICIT, "bingshucanjuan": 23673, "bingshuquanjuan": 0, "liutaobingshu": 0}
        self.game.quota.add("风火历练")
        self.run_task(lang="zh_tw", scan_if_missing=True, **XP)
        self.assertEqual(self.game.submitted, [1])
        self.assertEqual(self.game.stages, ["六", "绝境历练-最高"])

    def test_interrupted_sweep_recovers_only_with_a_fresh_snapshot(self):
        path = self.path
        snapshot(path, DEFICIT)
        self.game.settles = False
        self.run_task(success=False)
        self.game.settles = True
        self.run_task()
        self.assertEqual(self.game.submitted, [3])
        self.assertFalse(list(self.root.rglob("DailyRewards-*.txt")))
        snapshot(path, DEFICIT, at=datetime.now(timezone.utc) + timedelta(seconds=1))
        self.run_task()
        self.assertEqual(self.game.submitted, [3, 3])

    def test_separate_tasks_reuse_their_records_until_the_file_changes(self):
        path = self.path
        snapshot(path, DEFICIT)
        with patch.object(inv, "_report_history", wraps=inv._report_history) as decode:
            self.run_task()
            self.run_task()
        decode.assert_not_called()
        self.assertEqual(self.game.submitted, [3])
        path.write_text(path.read_text("utf-8-sig").replace("cuishan × 500", "cuishan × 400"), encoding="utf-8-sig")
        self.run_task()
        self.assertEqual(self.game.submitted, [3, 2])

    def test_scan_after_timeout_is_immediately_usable(self):
        path = self.path
        snapshot(path, DEFICIT)
        self.game.settles = False
        self.run_task(success=False)
        self.game.settles = True
        snapshot(path, DEFICIT, at=datetime.now(timezone.utc))
        self.run_task()
        self.assertEqual(self.game.submitted, [3, 3])

    def test_partial_local_snapshots_respect_device_and_file_scope(self):
        settings = inv.UploadSettings(inv.LOCAL_ONLY_MODE, "", BASE_URL, "test")
        path = self.path
        names = {"a": "a", "b": "b"}
        snapshot(path, {"a": 5, "b": 1}, device="device-A")
        snapshot(path, {"a": 7}, device="device-A", at=OLD + timedelta(seconds=1))
        snapshot(path, {"b": 99}, device="device-B", at=OLD + timedelta(seconds=2))
        snapshot(self.root / "StockReport-alt.txt", {"b": 100}, device="device-A")
        for _ in range(2):
            self.assertEqual(inv._local_inventory(self.root, settings, names, "device-A")[0], {"a": 7, "b": 1})
            inv._recent_reports.cache_clear()

    def test_mixed_reports_replay_once_and_ignore_a_truncated_append(self):
        path = self.root / "DailyRewards.txt"
        settings = inv.UploadSettings(inv.LOCAL_ONLY_MODE, "", BASE_URL)
        names = {"a": "甲", "b": "乙"}
        snapshot(path, {"a": 3}, device="device", scope="full")
        data = [
            {"entity_type": "agent", "operator_id": "a", "count": 2},
            {"entity_type": "item", "item_id": "b", "item_name": "乙", "count": 4},
        ]
        at = (OLD + timedelta(seconds=1)).isoformat()
        doc = inv.build_exchange_document(data, "mixed", at, at, "任务", "reward_delta", None, None)
        for _ in range(2):
            inv.append_inventory_report(path, doc, inv.LOCAL_ONLY_MODE, device_scope="device")
        for _ in range(2):
            self.assertEqual(inv._local_inventory(self.root, settings, names, "device")[0], {"a": 3, "b": 4})
            inv._recent_reports.cache_clear()
            with path.open("ab") as file:
                file.write((inv.REPORT_START + "\n道具：\n  甲 × 0\n").encode())

    def test_distinct_named_local_profiles_can_each_sweep_on_one_device(self):
        for profile in ("A", "B"):
            snapshot(self.root / f"StockReport-{profile}.txt", DEFICIT)
            self.game.auth["inventory_report_filename"] = profile
            self.run_task()
        self.assertEqual(self.game.submitted, [3, 3])

    def test_local_sweeps_are_independent_for_two_codes_on_the_same_device(self):
        self.game.auth["inventory_report_filename"] = ""
        context = SimpleNamespace(tasker=SimpleNamespace(controller=SimpleNamespace(uuid="test-device")))
        for token, counts in (("first", DEFICIT), ("second", {**WIND, "cuishan": 400})):
            settings = inv.UploadSettings(inv.LOCAL_ONLY_MODE, token, BASE_URL)
            inv.save_inventory_report(
                context, settings, self.root / "StockReport.txt", stock(counts, OLD.isoformat()), inv.LOCAL_ONLY_MODE
            )
        for token in ("first", "second", "first", "second"):
            self.game.auth["token"] = token
            inv._recent_reports.cache_clear()
            self.run_task()
        self.assertEqual(self.game.submitted, [3, 5])
        self.assertFalse(self.game.scans)

    def test_unconfirmed_sweep_only_blocks_its_own_code(self):
        context, state = self.read_stock(local=True)
        inv.begin_sweep(context, self.root, state, ["a"])
        inv.finish_sweep(self.root, state)
        self.assertNotIn("a", self.read_stock(local=True)[1]["counts"])
        self.assertEqual(self.read_stock(token="second", local=True)[1]["counts"], {"a": 5, "b": 4})
        self.assertNotIn("a", self.read_stock(local=True)[1]["counts"])

    def test_unconfirmed_tokenless_sweep_survives_adding_a_code(self):
        context, state = self.read_stock(token="", local=True)
        inv.begin_sweep(context, self.root, state, ["a"])
        inv.finish_sweep(self.root, state)
        self.assertNotIn("a", self.read_stock()[1]["counts"])
        self.assertIn("a", self.read_stock(age=time.time() + 1)[1]["counts"])

    def test_first_offline_run_reads_only_reports_scoped_to_current_code(self):
        self.game.auth.update(token="mine", inventory_report_filename="")
        for token, expected in ((None, []), ("other", []), ("mine", [3])):
            settings = inv.UploadSettings(inv.LOCAL_ONLY_MODE, token or "", BASE_URL)
            scope = (
                inv.report_device_scope(
                    SimpleNamespace(tasker=SimpleNamespace(controller=SimpleNamespace(uuid="test-device"))),
                    settings,
                )
                if token
                else None
            )
            snapshot(self.root / "DailyRewards.txt", DEFICIT, device=scope)
            self.run_task()
            self.assertEqual(self.game.submitted, expected)

    def test_fresh_scan_recovers_when_an_older_txt_block_has_a_broken_marker(self):
        path = self.root / "DailyRewards-test.txt"
        snapshot(path, WIND)
        text = path.read_text("utf-8-sig").replace("#@MaaYInventoryRefV2 {", "#@MaaYInventoryRefV2 !{")
        path.write_text(text, encoding="utf-8-sig")
        self.game.scan = DEFICIT
        self.run_task(scan_if_missing=True)
        self.assertEqual((self.game.scans, self.game.submitted), (["tab3-1"], [3]))

    def test_cloud_unknown_and_zero_require_valid_baselines(self):
        settings = inv.UploadSettings(inv.AUTO_UPLOAD_MODE, "code", BASE_URL)
        row = {
            "account_id": ACCOUNT.id,
            "entity_type": "item",
            "entries": {
                "a": {"count": 5},
                "b": {"count": 0, "listed_baseline_at": OLD.isoformat()},
            },
        }
        with patch("urllib.request.urlopen", side_effect=lambda *_a, **_kw: json_response([row])):
            names = dict.fromkeys("abc", "name")
            self.assertEqual(inv._cloud_inventory(ACCOUNT.id, settings, names)[0], {"b": 0})
            row["full_baseline_at"] = OLD.isoformat()
            self.assertEqual(inv._cloud_inventory(ACCOUNT.id, settings, names)[0], {"a": 5, "b": 0, "c": 0})
            with self.assertRaises(ValueError):
                inv._cloud_inventory("different", settings, names)

    def test_count_changed_before_start_never_clicks(self):
        snapshot(self.path)
        reserve = task.reserve

        def change_after_read(*args):
            patch = reserve(*args)
            self.game.count += 1
            return patch

        with patch.object(task, "reserve", change_after_read):
            self.run_task(success=False)
        self.assertEqual(self.game.submitted, [])

    def test_next_batch_uses_the_reported_items_without_reading_the_txt_again(self):
        snapshot(self.path)
        build = fixed.build_fixed_reward_results

        def actual_rewards(plan, names):
            results = build(plan, names)
            if plan.sweep_count == 3:
                next(r for r in results if r["item_id"] == "cuishan")["count"] = 65
            return results

        with (
            patch.object(fixed, "build_fixed_reward_results", actual_rewards),
            patch.object(inv, "_local_inventory", wraps=inv._local_inventory) as read,
        ):
            self.run_task()
        read.assert_called_once()
        self.assertEqual(self.game.submitted, [3, 1])
        self.run_task()
        self.assertEqual(self.game.submitted, [3, 1])

    def test_missing_reward_record_does_not_release_submission(self):
        snapshot(self.path)
        with patch.object(fixed.FixedRewardReporting, "run", return_value=CustomAction.RunResult(success=True)):
            self.run_task(success=False)
        self.run_task()
        self.assertEqual(self.game.submitted, [3])

    def test_settled_txt_prevents_duplicate_runs(self):
        snapshot(self.path)
        resource = self.resources["base"]
        ordinary = {n: resource.get_node_data(n) for n in (SCAN, task.CONFIG, task.START, "历练扫荡-读取实际次数")}
        self.run_task()
        self.assertEqual(self.game.submitted, [3])
        inv._recent_reports.cache_clear()  # A new agent has only the two TXT files.
        self.run_task()
        self.assertEqual(self.game.submitted, [3])
        self.assertEqual(ordinary, {n: resource.get_node_data(n) for n in ordinary})

    def test_transition_between_materials_and_experience(self):
        self.game.scan = {**DEFICIT, "bingshucanjuan": 23673, "bingshuquanjuan": 0, "liutaobingshu": 0}
        self.run_task(lang="zh_tw", scan_if_missing=True, **XP)
        self.assertEqual(self.game.submitted, [3, 1])
        self.assertEqual(self.game.scans, ["tab3-1"])
        self.assertEqual(self.game.stages, ["六", "绝境历练-最高"])
        report = (self.root / "DailyRewards-test.txt").read_text("utf-8-sig")
        self.assertIn("翠扇 × 120", report)
        self.assertIn("兵书残卷 × 100", report)

    def test_different_stages_share_one_budget(self):
        self.game.scan = {**WIND, "juanshan": 150, "beihuifengshan": 0}
        self.run_task(scan_if_missing=True)
        self.assertEqual(self.game.submitted, [1, 5])
        self.assertEqual(self.game.stages, ["四", "十二"])

    def read_stock(self, device="one", token="first", user="alice", server=BASE_URL, age=None, local=False):
        auth = {"mode": inv.LOCAL_ONLY_MODE if local else inv.AUTO_UPLOAD_MODE, "token": token, "base_url": server}
        context = SimpleNamespace(
            tasker=SimpleNamespace(controller=SimpleNamespace(uuid=device)), get_node_data=lambda _: {"attach": auth}
        )
        at = age or OLD.timestamp()
        stock = ({"a": 5, "b": 4}, dict.fromkeys("ab", at))
        with (
            patch.object(inv, "get_bound_account", return_value=ACCOUNT),
            patch.object(inv, "_cloud_inventory", return_value=(*stock, user)),
            patch.object(inv, "_local_inventory", return_value=stock),
        ):
            return context, inv.get_current_inventory(context, self.root, {"a": "a", "b": "b"})

    def test_same_account_id_is_scoped_by_user_and_server(self):
        context, original = self.read_stock()
        inv.begin_sweep(context, self.root, original, ["a"])
        for args, expected in [
            (("one", "first", "alice"), False),
            (("two", "new", "alice"), False),
            (("one", "second", "bob"), True),
            (("two", "new", "alice", "https://other.test"), True),
        ]:
            self.assertEqual("a" in self.read_stock(*args)[1]["counts"], expected)

    def test_partial_sync_cannot_clear_an_older_failed_batch(self):
        context, state = self.read_stock()
        for i, items in enumerate(["a", "ab"]):
            batch = inv.begin_sweep(context, self.root, state, items)
            rid = "myshare:" + batch["id"]
            record = {
                "record_id": rid,
                "record_type": "reward_delta",
                "entity_type": "item",
                "entries": [{"id": k, "count": 7} for k in items],
            }
            inv.apply_inventory_result(self.root, state, [record], uploaded=bool(i))
        self.assertEqual(state["counts"], {"a": 19, "b": 11})
        self.assertEqual(self.read_stock()[1]["counts"], {"b": 4})
        self.assertEqual(self.read_stock(age=time.time() + 1)[1]["counts"], {"a": 5, "b": 4})

    def test_local_scan_cannot_make_stale_cloud_stock_trustworthy(self):
        context, state = self.read_stock()
        inv.begin_sweep(context, self.root, state, ["a"])
        inv.finish_sweep(self.root, state)
        fresh = time.time() + 1
        self.assertIn("a", self.read_stock(local=True, age=fresh)[1]["counts"])
        self.assertNotIn("a", self.read_stock()[1]["counts"])
        self.assertIn("a", self.read_stock(age=fresh)[1]["counts"])

    def test_only_unconfirmed_sweeps_leave_pending_items(self):
        path = self.root / "data/inventory-maintenance/pending.json"
        snapshot(self.path)
        self.run_task()
        self.assertFalse(json.loads(path.read_text("utf8")) if path.exists() else {})
        context, state = self.read_stock(local=True)
        batch = inv.begin_sweep(context, self.root, state, ["a", "b"])
        inv.finish_sweep(self.root, state)
        self.assertEqual(list(json.loads(path.read_text("utf8"))), [batch["id"]])
        at = datetime.now(timezone.utc) + timedelta(seconds=1)
        inv.apply_inventory_result(self.root, state, stock({"a": 9}, at.isoformat())["records"])
        self.assertEqual(state["counts"], {"a": 9})
        self.assertEqual(json.loads(path.read_text("utf8"))[batch["id"]]["items"], ["b"])
        inv.apply_inventory_result(self.root, state, stock({"b": 3}, at.isoformat())["records"])
        self.assertEqual(state["counts"], {"a": 9, "b": 3})
        self.assertFalse(json.loads(path.read_text("utf8")))

    def test_parallel_plan_and_interrupted_submission(self):
        context, first = self.read_stock()
        _, other = self.read_stock()
        inv.begin_sweep(context, self.root, first, ["a"])
        with self.assertRaises(RuntimeError):
            inv.begin_sweep(context, self.root, other, ["a"])
        self.assertNotIn("a", self.read_stock(age=time.time())[1]["counts"])

    def test_local_profile_survives_temporary_cloud_binding(self):
        snapshot(self.root / "StockReport-A.txt", {**WIND, "cuishan": 300})
        self.game.auth["inventory_report_filename"] = "A"
        self.run_task()
        self.game.auth.update(mode=inv.AUTO_UPLOAD_MODE, token="temporary", inventory_report_filename="")
        with (
            patch.object(inv, "get_bound_account", return_value=ACCOUNT),
            patch.object(
                inv,
                "_cloud_inventory",
                return_value=(dict(WIND), dict.fromkeys(WIND, OLD.timestamp()), "alice"),
            ),
        ):
            self.run_task()
        self.game.auth.update(mode=inv.LOCAL_ONLY_MODE, token="", inventory_report_filename="A")
        self.run_task()
        self.assertEqual(self.game.submitted, [6, 1])

    def test_different_bound_account_refuses_scan_and_upload(self):
        self.game.auth.update(mode=inv.AUTO_UPLOAD_MODE, token=uuid4().hex)
        self.game.scan = DEFICIT
        response = json_response([{"entity_type": "item", "account_id": "other", "entries": {}}])
        with (
            patch.object(inv, "get_bound_account", return_value=ACCOUNT),
            patch("urllib.request.urlopen", return_value=response) as http,
        ):
            self.run_task(scan_if_missing=True, success=False)
        self.assertEqual(http.call_count, 1)
        self.assertEqual((self.game.submitted, self.game.scans), ([], []))

    def test_unapplied_record_cannot_release_stale_cloud_inventory(self):
        self.game.auth.update(mode=inv.AUTO_UPLOAD_MODE, token=uuid4().hex)
        entries = {k: {"count": v, "listed_baseline_at": OLD.isoformat()} for k, v in DEFICIT.items()}

        def respond(req, timeout):
            if req.full_url.endswith("/account"):
                return json_response({"id": ACCOUNT.id, "name": ACCOUNT.name})
            if req.full_url.endswith("/current?entity_type=item"):
                return json_response([{"account_id": ACCOUNT.id, "entity_type": "item", "entries": entries}])
            return json_response({"accepted": 1, "duplicates": 0, "history_only": 1})

        with patch("urllib.request.urlopen", side_effect=respond):
            self.run_task()
            self.run_task()
        self.assertEqual(self.game.submitted, [3])
