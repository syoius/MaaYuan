"""Exercise the bundled Pipeline in a native Tasker. Only the game and HTTP are simulated."""

import copy
import gc
import io
import json
import shutil
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from uuid import uuid4

import numpy as np
from maa.controller import CustomController
from maa.custom_action import CustomAction
from maa.resource import Resource
from maa.tasker import LoggingLevelEnum, Tasker

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent"))

from custom.action import inventory_maintenance as task  # noqa: E402
from custom.action import paged_item_recognition as bag  # noqa: E402
from custom.action.fixed_reward_reporting import FixedRewardReporting  # noqa: E402
from custom.action.general import NodeOverride, ResetCount, SubTask  # noqa: E402
from custom.action.inventory_reporting import (  # noqa: E402
    AUTO_UPLOAD_MODE,
    LOCAL_ONLY_MODE,
    BoundAccount,
    UploadSettings,
    append_inventory_report,
    build_exchange_document,
    report_device_scope,
)
from custom.action.maintenance_stock import (  # noqa: E402
    Stock,
    cloud_stock,
    finish_submission,
    local_stock,
    mark_submission,
    reconcile,
    stock_keys,
)
from custom.action.maintenance_training import BOOK_XP, load_goals  # noqa: E402

OLD = datetime(2026, 1, 1, tzinfo=timezone.utc)
ACCOUNT = BoundAccount("acc_test", "main")
BASE_URL = "https://example.test"
BASE = {
    "wind_fire_enabled": True,
    "wind_fire_sets": 1,
    "scan_if_missing": False,
    "stock_source": "local_report",
}


def snapshot(path, counts, *, at=OLD, invocation=None, device=None, owner=None, scope="listed"):
    items = [
        {"entity_type": "item", "item_id": key, "item_name": key, "count": value}
        for key, value in counts.items()
    ]
    instant = at.isoformat()
    doc = build_exchange_document(
        items,
        invocation or uuid4().hex,
        instant,
        instant,
        "背包-道具",
        "stock_snapshot",
        scope,
        owner,
    )
    append_inventory_report(path, doc, LOCAL_ONLY_MODE, device_scope=device)


def json_response(data):
    response = io.BytesIO(json.dumps({"statusCode": 200, "data": data}).encode())
    response.getcode = lambda: 200
    return response


def match(slot, value):
    param = {"roi": [slot * 10, 0, 5, 5], "lower": [value] * 3, "upper": [value] * 3, "count": 25}
    return {"type": "ColorMatch", "param": param}


class Game(CustomController):
    def __init__(self):
        self.energy = 20
        self.limit = 7
        self.count = 1
        self.result = False
        self.settles = True
        self.submitted = []
        self.scans = []
        self.scan = {}
        self.locked = set()
        self.stages = []
        self.quota = set()
        self.auth = {
            "base_url": BASE_URL,
            "token": "",
            "mode": LOCAL_ONLY_MODE,
            "inventory_report_filename": "test",
        }
        self.stuck = False
        self.wanted = 1
        self.label = ""
        super().__init__()

    def connect(self):
        return True

    def get_features(self):
        return 0

    def request_uuid(self):
        return "test-device"

    def screencap(self):
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        flags = [
            self.count,
            self.count > self.energy,
            self.count > self.wanted,
            self.result,
            self.label in self.quota,
        ]
        for i, value in enumerate(flags):
            frame[:5, i * 10 : i * 10 + 5] = int(value)
        return frame

    def click(self, x, y):
        if x == 10:
            self.count = self.limit
            self.result = False
        elif x == 20:
            if not self.stuck:
                self.count = max(1, self.count - 1)
        elif x == 30:
            self.submitted.append(self.count)
            self.energy -= self.count
            self.result = self.settles
        else:
            raise AssertionError((x, y))
        return True

    def stage(self, goal, stage, wanted, state):
        self.stages.append(stage.name)
        self.wanted = wanted
        self.label = goal.label
        result = real_plan(goal, stage, wanted, state)
        result["库存保持-超过计划"]["recognition"] = match(2, 1)
        result[f"找到{goal.kind}历练具体层数"]["recognition"] = (
            match(5, 1) if stage.name in self.locked else {"type": "DirectHit"}
        )
        return result


real_plan = task.plan_override


class Bag(CustomAction):
    def run(self, context, argv):
        params = json.loads(argv.custom_action_param)
        self.game.scans.append(params["snapshot_list"])
        if not self.game.scan:
            return False
        snapshot = {"snapshot": self.game.scan, "snapshot_at": datetime.now(timezone.utc).isoformat()}
        return context.override_pipeline({params["snapshot_node"]: {"attach": snapshot}})


def replay_overrides():
    interface = json.loads((ROOT / "assets/interface.json").read_text("utf-8"))
    overrides = next(t for t in interface["task"] if t["entry"] == task.ENTRY)["pipeline_override"]

    def set_node(name, **fields):
        overrides.setdefault(name, {}).update(fields)

    hit = {"type": "DirectHit"}
    nothing = {"type": "DoNothing"}

    def click(x):
        return {"type": "Click", "param": {"target": [x, 30, 1, 1]}}

    for kind in ("经验", "修为"):
        for name in (f"刷{kind}历练启动", f"选择你的{kind}历练", f"进入{kind}历练扫荡界面"):
            set_node(name, recognition=hit, action=nothing)
        set_node(f"找到{kind}历练具体层数", action=nothing)
    for label in ("风火", "地水", "阴阳", "经验"):
        set_node(f"进入你的{label}历练", recognition=hit, action=nothing)
    for name in ("背包识别-已在背包页", "背包识别-点击养成页", "背包识别-已在物品页", "已在界面-左半屏"):
        set_node(name, recognition=hit, action=nothing)
    set_node("背包识别-关闭物品过期弹窗", enabled=False)
    set_node(task.SCAN, recognition=hit)
    set_node("历练扫荡-自适应次数检测", recognition=hit, action=click(10))
    set_node("库存保持-超过计划", action=click(20))
    set_node(
        "库存保持-一次也不足",
        recognition={
            "type": "And",
            "param": {"all_of": [{"recognition": match(0, 1)}, {"recognition": match(1, 1)}]},
        },
    )
    set_node("历练扫荡-检测行动力是否充足", recognition=match(1, 1), action=click(20))
    for i in range(1, 7):
        set_node(task.COUNTER + str(i), recognition=match(0, i))
    set_node(task.START, recognition=hit, action=click(30))
    set_node("历练扫荡-固定奖励上报", recognition=match(3, 1))
    set_node("历练次数不足check", recognition=match(4, 1))
    set_node("体力不足check", enabled=False)
    set_node("下滑-密探列表-两行", enabled=False)
    nodes = ROOT / "assets/resource/base/pipeline/daily/inventory-maintenance.json"
    for name in ("背包识别-start", "返回主界面左半屏", *json.loads(nodes.read_text("utf-8"))):
        set_node(name)
    for node in overrides.values():
        node.update(pre_delay=0, post_delay=0, post_wait_freezes=0, rate_limit=1, timeout=90)
    return overrides


class MaintenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from maa.library import Library

        # Importing AgentServer selects the IPC library. The replay hosts callbacks in the Tasker process.
        server_mode = patch.object(Library, "is_agent_server", return_value=False)
        server_mode.start()
        cls.addClassCleanup(server_mode.stop)
        cls.addClassCleanup(gc.collect)
        cls.overrides = replay_overrides()
        cls.resources = {}
        Tasker.set_log_dir(Path(tempfile.gettempdir()) / "maayuan-maintenance-tests")
        Tasker.set_stdout_level(LoggingLevelEnum.Off)
        for lang in ("base", "zh_tw"):
            r = Resource()
            if not r.post_bundle(ROOT / "assets/resource" / lang).wait().status.succeeded:
                raise AssertionError("resource failed: " + lang)
            for action in (
                task.InventoryMaintenance,
                FixedRewardReporting,
                ResetCount,
                SubTask,
                NodeOverride,
            ):
                r.register_custom_action(action.__name__, action())
            cls.resources[lang] = r
        cls.addClassCleanup(cls.resources.clear)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        shutil.copyfile(ROOT / "assets/interface.json", self.root / "interface.json")
        self.game = Game()
        self.wind = load_goals(self.root, BASE)[0].targets
        self.deficit = {**self.wind, "cuishan": 500, "jinsishan": 1360}
        (self.root / "agent").mkdir()
        shutil.copyfile(ROOT / "agent/items.json", self.root / "agent/items.json")

    def run_task(self, lang="base", success=True, **options):
        resource = self.resources[lang]
        scanner = Bag()
        scanner.game = self.game
        resource.register_custom_action("PagedItemRecognition", scanner)
        game = self.game
        self.assertTrue(game.post_connection().wait().status.succeeded)
        engine = Tasker()
        self.assertTrue(engine.bind(resource, game))
        overrides = copy.deepcopy(self.overrides)
        overrides[task.ENTRY]["attach"] = {**BASE, **options}
        overrides["在线上传认证"] = {"attach": game.auth}
        with (
            patch.object(task, "REPO_ROOT", self.root),
            patch.object(bag, "REPO_ROOT", self.root),
            patch.object(task, "plan_override", game.stage),
        ):
            job = engine.post_task(task.ENTRY, overrides)
            end = time.monotonic() + 6
            while not job.status.done and time.monotonic() < end:
                time.sleep(0.005)
            if not job.status.done:
                engine.post_stop().wait()
                self.fail("库存保持未结束")
            nodes = [n.name for n in job.get().nodes]
            del scanner.game
            self.assertEqual(job.status.succeeded, success, nodes)
            return nodes

    def test_native_presets_and_shared_material_drops(self):
        interface = json.loads((self.root / "interface.json").read_text("utf-8"))
        options = interface["option"]
        ui = next(row for row in interface["task"] if row["entry"] == task.ENTRY)
        self.assertFalse(ui["default_check"])
        self.assertTrue(all("连接码" in res["option"] for res in interface["resource"]))
        switches = [options[key] for key in ui["option"] if options[key].get("icon")]
        self.assertEqual(len(switches), 4)
        for locale in ("base", "zh_tw"):
            path = ROOT / f"assets/resource/{locale}/pipeline/daily/inventory-maintenance.json"
            node = json.loads(path.read_text("utf-8"))[task.ENTRY]
            self.assertEqual(node["action"]["param"]["custom_action"], "InventoryMaintenance")
            config = node["attach"].copy()
            self.assertFalse(load_goals(self.root, config))
            self.assertFalse(load_goals(self.root, {**config, "wind_fire_sets": 1}))
            for switch in switches:
                self.assertTrue((ROOT / "assets" / switch["icon"]).is_file())
                cases = {case["name"]: case for case in switch["cases"]}
                self.assertEqual(cases["Yes"]["option"], cases["No"]["option"])
                quantity = options[cases["Yes"]["option"][0]]["cases"]
                self.assertEqual(len(quantity), 3)
                for choice in (cases["Yes"], quantity[1]):
                    config.update(choice["pipeline_override"][task.ENTRY]["attach"])
            wind, earth, yin, experience = load_goals(self.root, config)
            self.assertEqual([wind.label, earth.label, yin.label], ["风火历练", "地水历练", "阴阳历练"])
            self.assertEqual((wind.targets["cuishan"], experience.experience), (1140, 4772600))
            self.assertEqual(experience.gaps({"liutaobingshu": 478}), {})
            self.assertIsNone(experience.gaps({"liutaobingshu": 477}))
        goal = load_goals(self.root, BASE)[0]
        batches = goal.plan_batches(goal.gaps(self.deficit), set())
        self.assertEqual([(s.name, n) for s, n in batches], [("六", 3)])

    def exercise_hub(self, refused):
        token = uuid4().hex
        self.game.auth.update(mode=AUTO_UPLOAD_MODE, token=token)
        entries = {k: {"count": n, "listed_baseline_at": OLD.isoformat()} for k, n in self.deficit.items()}
        posts = []
        status_path = self.root / "DailyRewards-main-acc_test.txt"

        def respond(req, timeout):
            self.assertEqual(req.get_header("Authorization"), f"Bearer {token}")
            if req.full_url.endswith("/account"):
                return json_response({"id": ACCOUNT.id, "name": ACCOUNT.name})
            if req.full_url.endswith("/current?entity_type=item"):
                return json_response(
                    [
                        {
                            "user_id": "alice",
                            "account_id": ACCOUNT.id,
                            "entity_type": "item",
                            "entries": entries,
                        }
                    ]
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
            self.run_task(stock_source="yuanhub")
            self.run_task(stock_source="yuanhub")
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
            self.game.auth["mode"] = AUTO_UPLOAD_MODE
            self.run_task(stock_source="yuanhub")
        http.assert_not_called()
        self.assertFalse(self.game.submitted)

    def test_partial_fallback_keeps_wind_counts_and_reads_only_this_scan(self):
        snapshot(self.root / "StockReport-test.txt", self.deficit)
        self.game.scan = {"liutaobingshu": 239}
        self.run_task(experience_enabled=True, experience_target=2386300, scan_if_missing=True)
        self.assertEqual((self.game.scans, self.game.submitted), (["tab3-1"], [3]))
        self.game.scan = {}
        self.run_task(earth_water_enabled=True, earth_water_sets=1, scan_if_missing=True)
        self.assertEqual((self.game.scans, self.game.submitted), (["tab3-1"] * 2, [3]))

    def test_fallback_and_group_limit(self):
        snapshot(self.root / "StockReport-test.txt", dict.fromkeys(BOOK_XP, 0))
        self.game.locked.add("绝境历练-最高")
        self.run_task(wind_fire_enabled=False, experience_enabled=True, experience_target=2386300)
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
                    self.game = Game()
                    self.game.auth["inventory_report_filename"] = uuid4().hex
                    name = self.game.auth["inventory_report_filename"]
                    snapshot(self.root / f"StockReport-{name}.txt", self.deficit)
                    self.game.limit, self.game.energy, self.game.stuck = limit, energy, stuck
                    self.run_task(lang, success=bool(limit and not stuck))
                    self.assertEqual(self.game.submitted, result)
                    self.assertEqual(self.game.stages, ["六"])

    def test_other_groups_continue_after_quota(self):
        self.game.scan = {**self.deficit, "bingshucanjuan": 23673, "bingshuquanjuan": 0, "liutaobingshu": 0}
        self.game.quota.add("风火历练")
        self.run_task(lang="zh_tw", scan_if_missing=True, experience_enabled=True, experience_target=2386300)
        self.assertEqual(self.game.submitted, [1])
        self.assertEqual(self.game.stages, ["六", "绝境历练-最高"])

    def test_interrupted_sweep_recovers_only_with_a_fresh_snapshot(self):
        path = self.root / "StockReport-test.txt"
        snapshot(path, self.deficit)
        self.game.settles = False
        self.run_task(success=False)
        self.game.settles = True
        self.run_task()
        self.assertEqual(self.game.submitted, [3])
        self.assertFalse(list(self.root.rglob("DailyRewards-*.txt")))
        snapshot(path, self.deficit, at=datetime.now(timezone.utc) + timedelta(seconds=1))
        self.run_task()
        self.assertEqual(self.game.submitted, [3, 3])

    def test_partial_local_snapshots_respect_device_and_file_scope(self):
        settings = UploadSettings(LOCAL_ONLY_MODE, "", BASE_URL, "test")
        path = self.root / "StockReport-test.txt"
        names = {"a": "a", "b": "b"}
        snapshot(path, {"a": 5, "b": 1}, device="device-A")
        snapshot(path, {"a": 7}, device="device-A", at=OLD + timedelta(seconds=1))
        snapshot(path, {"b": 99}, device="device-B", at=OLD + timedelta(seconds=2))
        snapshot(self.root / "StockReport-alt.txt", {"b": 100}, device="device-A")
        self.assertEqual(local_stock(self.root, settings, names, "device-A").counts, {"a": 7, "b": 1})

    def test_distinct_named_local_profiles_can_each_sweep_on_one_device(self):
        for profile in ("A", "B"):
            snapshot(self.root / f"StockReport-{profile}.txt", self.deficit)
            self.game.auth["inventory_report_filename"] = profile
            self.run_task()
        self.assertEqual(self.game.submitted, [3, 3])

    def test_first_offline_run_reads_only_reports_scoped_to_current_code(self):
        self.game.auth.update(token="mine", inventory_report_filename="")
        for token, expected in ((None, []), ("other", []), ("mine", [3])):
            settings = UploadSettings(LOCAL_ONLY_MODE, token or "", BASE_URL)
            scope = (
                report_device_scope(
                    SimpleNamespace(tasker=SimpleNamespace(controller=SimpleNamespace(uuid="test-device"))),
                    settings,
                )
                if token
                else None
            )
            snapshot(self.root / "DailyRewards.txt", self.deficit, device=scope)
            self.run_task()
            self.assertEqual(self.game.submitted, expected)

    def test_fresh_scan_recovers_when_an_older_txt_block_has_a_broken_marker(self):
        path = self.root / "DailyRewards-test.txt"
        snapshot(path, self.wind)
        text = path.read_text("utf-8-sig").replace("#@MaaYInventoryRefV2 {", "#@MaaYInventoryRefV2 !{")
        path.write_text(text, encoding="utf-8-sig")
        self.game.scan = self.deficit
        self.run_task(scan_if_missing=True)
        self.assertEqual((self.game.scans, self.game.submitted), (["tab3-1"], [3]))

    def test_cloud_unknown_and_zero_require_valid_baselines(self):
        settings = UploadSettings(AUTO_UPLOAD_MODE, "code", BASE_URL)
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
            self.assertEqual(cloud_stock(ACCOUNT.id, settings, names).counts, {"b": 0})
            row["full_baseline_at"] = OLD.isoformat()
            self.assertEqual(cloud_stock(ACCOUNT.id, settings, names).counts, {"a": 5, "b": 0, "c": 0})
            with self.assertRaises(ValueError):
                cloud_stock("different", settings, names)

    def test_count_changed_before_start_never_clicks(self):
        snapshot(self.root / "StockReport-test.txt", self.deficit)
        reserve = task.reserve

        def change_after_read(*args):
            patch = reserve(*args)
            self.game.count += 1
            return patch

        with patch.object(task, "reserve", change_after_read):
            self.run_task(success=False)
        self.assertEqual(self.game.submitted, [])

    def test_settled_txt_prevents_duplicate_runs(self):
        snapshot(self.root / "StockReport-test.txt", self.deficit)
        resource = self.resources["base"]
        ordinary = {n: resource.get_node_data(n) for n in (task.SCAN, task.CONFIG, task.START, task.CHECK)}
        self.run_task()
        self.assertEqual(self.game.submitted, [3])
        self.run_task()
        self.assertEqual(self.game.submitted, [3])
        self.assertEqual(ordinary, {n: resource.get_node_data(n) for n in ordinary})

    def test_transition_between_materials_and_experience(self):
        self.game.scan = {**self.deficit, "bingshucanjuan": 23673, "bingshuquanjuan": 0, "liutaobingshu": 0}
        self.run_task(lang="zh_tw", scan_if_missing=True, experience_enabled=True, experience_target=2386300)
        self.assertEqual(self.game.submitted, [3, 1])
        self.assertEqual(self.game.scans, ["tab3-1"])
        self.assertEqual(self.game.stages, ["六", "绝境历练-最高"])
        report = (self.root / "DailyRewards-test.txt").read_text("utf-8-sig")
        self.assertIn("翠扇 × 120", report)
        self.assertIn("兵书残卷 × 100", report)

    def test_different_stages_share_one_budget(self):
        self.game.scan = {**self.wind, "juanshan": 150, "beihuifengshan": 0}
        self.run_task(scan_if_missing=True)
        self.assertEqual(self.game.submitted, [1, 5])
        self.assertEqual(self.game.stages, ["四", "十二"])

    def test_same_account_id_is_scoped_by_user_and_server(self):
        def state(device, token, user, server=BASE_URL):
            settings = UploadSettings(AUTO_UPLOAD_MODE, token, server)
            return {"keys": stock_keys(settings, device, "acc_main", user)}

        original = state("one", "first", "alice")
        stock = Stock({"a": 10}, {"a": OLD.timestamp()})
        reconcile(self.root, original, stock, True)
        batch = {"id": "draft", "started": datetime.now(timezone.utc).isoformat()}
        mark_submission(self.root, original, batch, ["a"])
        finish_submission(self.root, original)
        for key, expected in [
            (state("one", "first", "alice"), False),
            (state("two", "new", "alice"), False),
            (state("one", "second", "bob"), True),
            (state("two", "new", "alice", "https://other.test"), True),
        ]:
            current = Stock({"a": 10}, {"a": OLD.timestamp()})
            reconcile(self.root, key, current, True)
            self.assertEqual(bool(current.counts), expected)

    def test_partial_sync_cannot_clear_an_older_failed_batch(self):
        settings = UploadSettings(AUTO_UPLOAD_MODE, "first", BASE_URL)
        keys = stock_keys(settings, "device", "acc_main", "alice")
        state = {"keys": keys}
        original = Stock({"a": 5, "b": 4}, dict.fromkeys("ab", OLD.timestamp()))
        reconcile(self.root, state, original, True)
        for i, items in enumerate(["a", "ab"]):
            state["batch"] = {"id": str(i), "started": datetime.now(timezone.utc).isoformat()}
            mark_submission(self.root, state, state["batch"], items)
            during = time.time()
            finish_submission(self.root, state, settled=True, uploaded=bool(i))
        for cloud, at, ids, want in [
            (True, OLD.timestamp(), set(), {"b": 4}),
            (True, during, set(), {}),
            (False, OLD.timestamp(), set(), {}),
            (False, OLD.timestamp(), {("myshare:1", "a"), ("myshare:1", "b")}, {"a": 5, "b": 4}),
            (False, OLD.timestamp(), {("myshare:1", "a")}, {"a": 5}),
            (False, OLD.timestamp() - 1, {("myshare:1", "a")}, {}),
            (True, time.time() + 1, set(), {"a": 5, "b": 4}),
        ]:
            current = Stock({"a": 5, "b": 4}, dict.fromkeys("ab", at), ids)
            reconcile(self.root, {"keys": keys}, current, cloud)
            self.assertEqual(current.counts, want)

    def test_parallel_plan_and_interrupted_submission(self):
        states = [{"keys": {"device": "test"}} for _ in range(2)]
        for s in states:
            reconcile(self.root, s, Stock(), False)
        batch = {"id": "test", "started": datetime.now(timezone.utc).isoformat()}
        mark_submission(self.root, states[0], batch, ["a"])
        with self.assertRaises(RuntimeError):
            mark_submission(self.root, states[1], batch, ["a"])
        current = Stock({"a": 4}, {"a": time.time()})
        reconcile(self.root, {"keys": {"device": "test"}}, current, False)
        self.assertFalse(current.counts)

    def test_local_profile_survives_temporary_cloud_binding(self):
        snapshot(self.root / "StockReport-A.txt", {**self.wind, "cuishan": 300})
        self.game.auth["inventory_report_filename"] = "A"
        self.run_task()
        self.game.auth.update(token="temporary", inventory_report_filename="")
        with (
            patch.object(task, "get_bound_account", return_value=ACCOUNT),
            patch.object(
                task.inventory,
                "cloud_stock",
                return_value=Stock(dict(self.wind), dict.fromkeys(self.wind, OLD.timestamp())),
            ),
        ):
            self.run_task(stock_source="yuanhub")
        self.game.auth.update(token="", inventory_report_filename="A")
        self.run_task()
        self.assertEqual(self.game.submitted, [6, 1])

    def test_different_bound_account_refuses_scan_and_upload(self):
        self.game.auth.update(mode=AUTO_UPLOAD_MODE, token=uuid4().hex)
        self.game.scan = self.deficit
        response = json_response([{"entity_type": "item", "account_id": "other", "entries": {}}])
        with (
            patch.object(task, "get_bound_account", return_value=ACCOUNT),
            patch("urllib.request.urlopen", return_value=response) as http,
        ):
            self.run_task(stock_source="yuanhub", scan_if_missing=True, success=False)
        self.assertEqual(http.call_count, 1)
        self.assertEqual((self.game.submitted, self.game.scans), ([], []))

    def test_unapplied_record_cannot_release_stale_cloud_inventory(self):
        self.game.auth.update(mode=AUTO_UPLOAD_MODE, token=uuid4().hex)
        entries = {k: {"count": v, "listed_baseline_at": OLD.isoformat()} for k, v in self.deficit.items()}

        def respond(req, timeout):
            if req.full_url.endswith("/account"):
                return json_response({"id": ACCOUNT.id, "name": ACCOUNT.name})
            if req.full_url.endswith("/current?entity_type=item"):
                return json_response([{"account_id": ACCOUNT.id, "entity_type": "item", "entries": entries}])
            return json_response({"accepted": 1, "duplicates": 0, "history_only": 1})

        with patch("urllib.request.urlopen", side_effect=respond):
            self.run_task(stock_source="yuanhub")
            self.run_task(stock_source="yuanhub")
        self.assertEqual(self.game.submitted, [3])
