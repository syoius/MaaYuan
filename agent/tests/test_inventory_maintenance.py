import io
import json
import re
import shutil
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent"))

from custom.action import inventory_maintenance as task  # noqa: E402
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
    ReportTarget,
    Stock,
    SweepHistory,
    cloud_stock,
    local_stock,
    report_records,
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


class Game:
    """Supply Maa screenshots and node outcomes; plan, reports and HTTP client run normally."""

    def __init__(self):
        self.tasker = SimpleNamespace(stopping=False, controller=self)
        self.uuid = "test-device"
        self.auth = {
            "mode": LOCAL_ONLY_MODE,
            "base_url": BASE_URL,
            "inventory_report_filename": "test",
            "token": "",
        }
        self.count = 12
        self.energy = 20
        self.scan = {}
        self.scans = []
        self.submitted = []
        self.focus = []
        self.locked = set()
        self.stages = []
        self.settles = True

    def clone(self):
        return self

    def get_node_data(self, node):
        if node == task.AUTH_NODE_NAME:
            return {"attach": self.auth}
        return {"action": {"param": {"custom_action_param": {"snapshot_list": "tab3-1"}}}}

    def post_screencap(self):
        return SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: self.count))

    def run_recognition(self, node, image, overrides=None):
        if node == task.COUNTER:
            expected = overrides[node]["recognition"]["param"]["expected"][0]
            result = SimpleNamespace(text=str(image))
            return SimpleNamespace(
                hit=bool(re.fullmatch(expected, result.text)),
                filtered_results=[result],
                all_results=[result],
            )
        return SimpleNamespace(hit=node == task.START or self.count > self.energy)

    def run_task(self, entry, overrides):
        end = entry
        if entry == "库存保持-进度":
            self.focus.append(overrides[entry]["focus"])
        elif entry == "背包识别-start":
            params = overrides[task.SCAN]["action"]["param"]["custom_action_param"]
            self.scans.append(params["snapshot_list"])
            if self.scan:
                snapshot(
                    Path(params["inventory_report_path"]),
                    self.scan,
                    at=datetime.now(timezone.utc),
                    invocation=params["invocation_id"],
                    device=report_device_scope(
                        self, UploadSettings(LOCAL_ONLY_MODE, self.auth["token"], BASE_URL)
                    ),
                    owner=params["local_account_id"],
                )
            end = task.SCAN
        elif entry.startswith("刷") and entry.endswith("历练启动"):
            kind = entry[1:3]
            param = overrides[f"找到{kind}历练具体层数"]["recognition"]["param"]
            level = param.get("expected", param.get("template"))
            self.stages.append(level)
            end = task.LOCKED if level in self.locked else f"想扫荡几次{kind}历练"
            self.count = 12
        elif entry == task.RED_COST:
            self.count -= 1
        elif entry == task.START:
            self.submitted.append(self.count)
            self.energy -= self.count
            if not self.settles:
                return None
            end = task.SETTLED
        elif entry != task.HOME:
            raise AssertionError(f"Unexpected task {entry}")
        return SimpleNamespace(
            status=SimpleNamespace(succeeded=True),
            nodes=[SimpleNamespace(name=end, completed=True)],
        )


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "agent").mkdir()
        shutil.copyfile(ROOT / "assets/interface.json", self.root / "interface.json")
        shutil.copyfile(ROOT / "agent/items.json", self.root / "agent/items.json")
        self.game = Game()
        self.wind = load_goals(self.root, BASE)[0].targets
        self.deficit = {
            **self.wind,
            "cuishan": self.wind["cuishan"] - 70,
            "jinsishan": self.wind["jinsishan"] - 80,
        }

    def run_task(self, **options):
        task.execute(self.game, {**BASE, **options}, self.root)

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
            for switch in switches:
                self.assertTrue((ROOT / "assets" / switch["icon"]).is_file())
                cases = {case["name"]: case for case in switch["cases"]}
                self.assertEqual(cases["Yes"]["option"], cases["No"]["option"])
                quantity = options[cases["Yes"]["option"][0]]["cases"]
                self.assertEqual(len(quantity), 3)
                for choice in (cases["Yes"], quantity[1]):
                    config.update(choice["pipeline_override"][task.ENTRY]["attach"])
            wind, earth, yin, experience = load_goals(self.root, config)
            self.assertEqual(
                [wind.label, earth.label, yin.label], ["风火历练", "地水历练", "阴阳历练"]
            )
            self.assertEqual((wind.targets["cuishan"], experience.experience), (1140, 4772600))
            self.assertEqual(experience.gaps({"liutaobingshu": 478}), {})
            self.assertIsNone(experience.gaps({"liutaobingshu": 477}))
        goal = load_goals(self.root, BASE)[0]
        batches = goal.plan_batches(goal.gaps(self.deficit), set())
        self.assertEqual([(s.name, n) for s, n in batches], [("六", 3)])

    def exercise_hub(self, refused):
        token = uuid4().hex
        self.game.auth.update(mode=AUTO_UPLOAD_MODE, token=token)
        entries = {
            k: {"count": n, "listed_baseline_at": OLD.isoformat()} for k, n in self.deficit.items()
        }
        posts = []
        status_path = (
            UploadSettings(AUTO_UPLOAD_MODE, token, BASE_URL).bound_directory(self.root)
            / "DailyRewards-main-acc_test.txt"
        )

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
        names = {e["id"]: e["name"] for e in doc["entries"]}
        (row,) = report_records(status_path, names)
        self.assertEqual(
            (row.id, row.owner, row.counts),
            (doc["record_id"], ACCOUNT.id, {"cuishan": 120, "jinsishan": 90}),
        )
        self.assertIn(
            "自动上报失败" if refused else "自动上报成功", status_path.read_text("utf-8-sig")
        )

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
        self.assertTrue(any("地水历练库存未知" in msg for msg in self.game.focus))
        self.assertTrue(any("背包盘点失败" in msg for msg in self.game.focus))

    def test_locked_stage_and_limits(self):
        snapshot(self.root / "StockReport-test.txt", dict.fromkeys(BOOK_XP, 0))
        self.game.locked.add("绝境历练")
        self.run_task(wind_fire_enabled=False, experience_enabled=True, experience_target=2386300)
        self.assertEqual(self.game.stages, ["绝境历练", "aozhan.png"])
        self.assertEqual(self.game.submitted, [6])
        for count, energy, planned, result in [(12, 20, 3, 3), (7, 4, 6, 4), (1, 0, 1, 0)]:
            self.game.count, self.game.energy = count, energy
            self.assertEqual(task.affordable_count(self.game, planned), result)
        self.game.count = "?"
        with self.assertRaisesRegex(ValueError, "扫荡次数"):
            task.affordable_count(self.game, 3)

    def test_interrupted_sweep_recovers_only_with_a_fresh_snapshot(self):
        path = self.root / "StockReport-test.txt"
        snapshot(path, self.deficit)
        self.game.settles = False
        with self.assertRaisesRegex(RuntimeError, "结算"):
            self.run_task()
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
        target = ReportTarget(self.root / "DailyRewards-test.txt", None, "device-A")
        names = {"a": "a", "b": "b"}
        snapshot(path, {"a": 5, "b": 1}, device="device-A")
        snapshot(path, {"a": 7}, device="device-A", at=OLD + timedelta(seconds=1))
        snapshot(path, {"b": 99}, device="device-B", at=OLD + timedelta(seconds=2))
        snapshot(self.root / "StockReport-alt.txt", {"b": 100}, device="device-A")
        self.assertEqual(local_stock(self.root, settings, names, target).counts, {"a": 7, "b": 1})

    def test_distinct_named_local_profiles_can_each_sweep_on_one_device(self):
        for profile in ("A", "B"):
            snapshot(self.root / f"StockReport-{profile}.txt", self.deficit)
            self.game.auth["inventory_report_filename"] = profile
            self.run_task()
        self.assertEqual(self.game.submitted, [3, 3])

    def test_first_offline_run_reads_only_reports_scoped_to_current_code(self):
        self.game.auth.update(token="mine", inventory_report_filename="")
        with patch.object(task, "get_bound_account", side_effect=OSError("offline")):
            for token, expected in ((None, []), ("other", []), ("mine", [3])):
                settings = UploadSettings(LOCAL_ONLY_MODE, token or "", BASE_URL)
                scope = report_device_scope(self.game, settings) if token else None
                snapshot(self.root / "DailyRewards.txt", self.deficit, device=scope)
                self.run_task()
                self.assertEqual(self.game.submitted, expected)

    def test_fresh_scan_recovers_when_an_older_txt_block_has_a_broken_marker(self):
        path = self.root / "DailyRewards-test.txt"
        snapshot(path, self.wind)
        text = path.read_text("utf-8-sig").replace(
            "#@MaaYInventoryRefV2 {", "#@MaaYInventoryRefV2 !{"
        )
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
            self.assertEqual(
                cloud_stock(ACCOUNT.id, settings, names).counts, {"a": 5, "b": 0, "c": 0}
            )
            with self.assertRaises(ValueError):
                cloud_stock("different", settings, names)

    def history(self, device="first", code="one"):
        return closing(
            SweepHistory(self.root, device, UploadSettings(AUTO_UPLOAD_MODE, code, BASE_URL))
        )

    def test_receipt_applies_to_original_baseline_but_not_in_flight_snapshot(self):
        with self.history() as history:
            history.bind(ACCOUNT, "alice")
            invocation, started = history.begin(["a"], {"a": OLD})
            history.finish(invocation, confirmed=True)
        fresh = datetime.now(timezone.utc) + timedelta(seconds=1)
        for cloud, baseline, receipt, expected in (
            (True, OLD, False, True),
            (True, started, True, False),
            (False, OLD, False, False),
            (False, OLD, True, True),
            (False, started, True, False),
            (True, fresh, False, True),
        ):
            with (
                self.subTest(cloud=cloud, baseline=baseline, receipt=receipt),
                self.history() as history,
            ):
                history.bind(ACCOUNT, "alice")
                stock = Stock(
                    {"a": 1}, {"a": baseline}, {"myshare:" + invocation} if receipt else set()
                )
                history.mask(stock, cloud=cloud)
                self.assertEqual("a" in stock.counts, expected)

    def test_same_account_id_is_scoped_by_owner_across_devices(self):
        with self.history() as history:
            history.bind(ACCOUNT, "alice")
            attempt, _ = history.begin(["a"], {"a": OLD})
            history.finish(attempt)
        for device, code, owner, expected in (
            ("first", "one", "alice", False),
            ("other", "new", "alice", False),
            ("other", "bob-code", "bob", True),
            ("first", "third", "charlie", True),
        ):
            with self.subTest(owner=owner), self.history(device, code) as history:
                history.bind(ACCOUNT, owner)
                stock = Stock({"a": 1}, {"a": OLD}, user_id=owner)
                history.mask(stock, cloud=True)
                self.assertEqual(bool(stock.counts), expected)

    def test_restart_and_later_ack_cannot_release_an_older_uncertain_sweep(self):
        with self.history() as history:
            history.bind(ACCOUNT, "alice")
            history.begin(["a"], {"a": OLD})
        during = datetime.now(timezone.utc)
        with self.history() as history:
            history.bind(ACCOUNT, "alice")
            stock = Stock({"a": 1}, {"a": during})
            history.mask(stock, cloud=True)
            self.assertFalse(stock.counts)
            # Allow the current run to continue with its own fresh backpack reading.
            new_id, _ = history.begin(["a"], {"a": OLD})
            history.finish(new_id, confirmed=True)
            for clock, usable in (
                (OLD, False),
                (datetime.now(timezone.utc) + timedelta(seconds=1), True),
            ):
                stock = Stock({"a": 1}, {"a": clock})
                history.mask(stock, cloud=True)
                self.assertEqual(bool(stock.counts), usable)
