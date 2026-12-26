import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np


AGENT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_ROOT))

from custom.action import operator_scan_upload as uploads
from custom.action import inventory_reporting  # noqa: E402
from custom.action.agent_info_collector import (  # noqa: E402
    DISC_CELLS,
    HUAJI_MAX_ROI,
    ODDITY_ROWS,
    PAGE_NODES,
    ROI_CONFIGS,
    AgentInfoCollector,
    _AgentInfoReader,
    _clean_operator_name,
    _has_awakened_badge,
    _huaji_nodes,
    _is_sp_huaji_layout,
    _is_pending_awaken_layout,
    _is_max_huaji_layout,
    _normalise,
    _operator_name_key,
    _regular_huaji_advance_state,
    _ratio,
)


class AgentInfoCollectorParsingTests(unittest.TestCase):
    def setUp(self):
        from custom.action.operator_growth_exchange import _operator_catalog_by_id

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        token_store = patch.object(
            inventory_reporting, "TOKEN_STORE_PATH", Path(directory.name) / "yuanhub_connection.json"
        )
        token_store.start()
        self.addCleanup(token_store.stop)
        _operator_catalog_by_id.cache_clear()
        self.addCleanup(_operator_catalog_by_id.cache_clear)
        def confirm_page_click(reader, key, image, target, source):
            reader.click(reader._roi_config["clicks"][key], image, settle_ms=0)
            return reader._require_page(target)
        navigation = patch.object(_AgentInfoReader, "_click_until_page", autospec=True, side_effect=confirm_page_click)
        navigation.start()
        self.addCleanup(navigation.stop)

    def test_scan_mode_select_wires_both_resources_and_runtime(self):
        root = Path(__file__).resolve().parents[2]
        interface = json.loads((root / "assets/interface.json").read_text())
        collection = next(case for case in interface["option"]["百宝箱-模式"]["cases"]
                          if case["name"] == "采集密探信息")
        self.assertNotIn("密探采集扫描模式", collection["option"])
        self.assertIn("高级设置", collection["option"])
        advanced_yes = next(case for case in interface["option"]["高级设置"]["cases"] if case["name"] == "Yes")
        self.assertEqual(advanced_yes["option"], ["密探采集扫描模式", "最大重试次数"])
        option = interface["option"]["密探采集扫描模式"]
        self.assertEqual(option["default_case"], "增强模式")
        self.assertEqual(option["type"], "select")
        for resource in ("base", "zh_tw"):
            pipeline = json.loads((root / f"assets/resource/{resource}/pipeline/agent_info_collector.json").read_text())
            self.assertEqual(pipeline["密探采集扫描模式配置"]["attach"], {"scan_mode": "enhanced"})
            for case in option["cases"]:
                mode = {"普通模式": "normal", "增强模式": "enhanced"}[case["name"]]
                node = case["pipeline_override"]["密探采集扫描模式配置"]
                self.assertEqual(node["attach"], {"scan_mode": mode})
                context = SimpleNamespace(get_node_data=lambda name: node if name == "密探采集扫描模式配置" else None)
                with patch("custom.action.agent_info_collector._AgentInfoReader") as reader:
                    reader.return_value.run.return_value = True
                    result = AgentInfoCollector().run(context, SimpleNamespace(custom_action_param={"scan_mode": "opposite"}))
                    self.assertTrue(result.success)
                    self.assertEqual(reader.call_args.args[1]["scan_mode"], mode)

    def test_scan_mode_default_and_invalid_value(self):
        with patch.object(_AgentInfoReader, "_load_operators", return_value={}):
            self.assertEqual(_AgentInfoReader(Mock(), {}).scan_mode, "enhanced")
            for mode in ("normal", "enhanced"):
                self.assertEqual(_AgentInfoReader(Mock(), {"scan_mode": mode}).scan_mode, mode)
            with self.assertRaisesRegex(ValueError, "未知密探扫描模式"):
                _AgentInfoReader(Mock(), {"scan_mode": "typo"})

    def test_disc_comparison_reports_loadouts_from_both_configs(self):
        import custom.action.agent_info_collector as collector
        from custom.action.operator_growth_exchange import set_operator_catalog

        main = np.zeros((1280, 720, 3), dtype=np.uint8)
        second = main.copy()
        second[221:447, 32:138] = 255
        operator = {"id": "test", "name": "王粲", "discs": [
            {"ot_name": "甲"}, {"ot_name": "乙"}, {"ot_name": "丙"},
        ]}
        set_operator_catalog({"OPERATORS": [operator]})
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.params = {"scan_single": False}
        reader.max_operators = 2
        reader.roi = ROI_CONFIGS["代号鸢"]
        reader.operators = {"王粲": operator}
        reader.context = SimpleNamespace(run_task=Mock())
        reader._require_page = Mock(return_value=main)
        reader._ensure_running = Mock()
        reader.screenshot = Mock(side_effect=(main, second, main))
        reader.click = Mock()
        reader._read_main = Mock(return_value={"name_raw": "王粲", "operator_id": "test"})

        def collect_discs(main_record, comparison=None):
            original = [
                {"index": 1, "available": True, "label": "命盘一", "slots": [{"position": "r1c1", "state": "active", "name": "甲"}]},
                {"index": 2, "available": True, "label": "命盘二", "slots": [{"position": "r1c2", "state": "active", "name": "乙"}]},
            ]
            comparison["enhanced_configs"] = [original[0], {
                "index": 2, "available": True, "label": "命盘二",
                "slots": [{"position": "r1c2", "state": "active", "name": "丙"}],
            }]
            comparison["captures"] = [{"index": 1, "cells": []}, {"index": 2, "cells": []}]
            comparison["navigation"] = {"switched": True, "restored": True, "restored_label": "命盘一"}
            return original

        reader._collect_discs = Mock(side_effect=collect_discs)

        with tempfile.TemporaryDirectory() as directory, patch.object(
            collector, "REPO_ROOT", Path(directory)
        ):
            self.assertTrue(reader.run_disc_comparison())
            output = next(Path(directory).glob("AgentDiscOcrComparison-*/report.json"))
            report = json.loads(output.read_text(encoding="utf-8"))
            row = report["records"][0]
            self.assertEqual(len(row["configs"]), 2)
            self.assertEqual(row["name_raw"], "王粲")
            self.assertEqual(row["original"]["section_status"], "ready")
            self.assertEqual(row["original"]["disc_loadouts"][1]["discs"], [{"ot_name": "乙"}])
            self.assertEqual(row["enhanced"]["disc_loadouts"][1]["discs"], [{"ot_name": "丙"}])
            self.assertEqual(report["summary"]["different_loadouts"], 1)

        self.assertEqual(reader._collect_discs.call_count, 1)
        self.assertEqual(reader.click.call_count, 1)
        self.assertEqual(report["summary"]["samples"], 1)
        self.assertEqual(reader.screenshot.call_count, 3)

    def test_disc_comparison_is_hidden_from_treasure_box(self):
        root = Path(__file__).resolve().parents[2]
        interface = json.loads((root / "assets/interface.json").read_text(encoding="utf-8"))
        cases = interface["option"]["百宝箱-模式"]["cases"]
        self.assertNotIn("对比命盘 OCR", [case["name"] for case in cases])
        for resource in ("base", "zh_tw"):
            pipeline = json.loads(
                (root / f"assets/resource/{resource}/pipeline/agent_info_collector.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                pipeline["密探采集命盘对比模式配置"]["attach"],
                {"disc_compare": False},
            )

    def test_disc_comparison_dispatch_skips_upload_flow(self):
        import custom.action.agent_info_collector as collector

        class Reader:
            def __init__(self, context, params, **kwargs):
                self.params = params

            def run_disc_comparison(self):
                self_ran.append(self.params)
                return True

        self_ran = []
        nodes = {
            "密探采集命盘对比模式配置": {"attach": {"disc_compare": True}},
            "密探采集上报配置": {"attach": {"upload": True}},
        }
        context = SimpleNamespace(get_node_data=lambda name: nodes[name])
        argv = SimpleNamespace(custom_action_param={"resource": "base"})
        with (
            patch.object(collector, "_AgentInfoReader", Reader),
            patch.object(collector, "read_upload_settings") as upload_settings,
        ):
            result = AgentInfoCollector().run(context, argv)
        self.assertTrue(result.success)
        self.assertEqual(len(self_ran), 1)
        upload_settings.assert_not_called()

    def test_disc_comparison_scan_uses_both_configs_and_restores_first(self):
        first = np.full((1280, 720, 3), 40, dtype=np.uint8)
        second = np.full((1280, 720, 3), 80, dtype=np.uint8)
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.roi = ROI_CONFIGS["代号鸢"]
        reader.operators = {}
        reader._require_page = Mock(return_value=first)
        def toggle(previous, previous_fingerprint=None):
            reader._require_page.return_value = second if previous == "命盘一" else first
            return True
        reader._toggle_disc = Mock(side_effect=toggle)
        reader.click = Mock()
        reader._ensure_running = Mock()
        reader._sleep_checked = Mock()

        def ocr_text(image, roi):
            if roi == (180, 142, 101, 42):
                return "命盘一" if image is first else "命盘二"
            if roi == DISC_CELLS[0][1]:
                return "甲 生效中0O" if image is first else "乙 生效中0O"
            if roi == reader._disc_name_roi(DISC_CELLS[0][1]):
                return "甲" if image is first else "乙"
            if roi == (0, 0, 720, 1280):
                name = "甲" if image.mean() < 60 else "丙"
                return name if image.shape[0] <= 140 else name + " 生效中0O"
            return ""

        reader.ocr_text = Mock(side_effect=ocr_text)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            screens = root / "screens"
            cells = root / "cells"
            screens.mkdir()
            cells.mkdir()
            comparison = {"screen_dir": screens, "cell_dir": cells,
                          "operator_index": 1, "captures": []}
            original = reader._collect_discs({}, comparison=comparison)
            enhanced = comparison["enhanced_configs"]
            self.assertEqual([c["label"] for c in original], ["命盘一", "命盘二"])
            self.assertEqual(original[1]["slots"][0]["name"], "乙")
            self.assertEqual(original[1]["slots"][0]["cell_name"], "乙0O")
            self.assertEqual(enhanced[1]["slots"][0]["name"], "丙")
            self.assertEqual(enhanced[1]["slots"][0]["cell_name"], "丙0O")
            self.assertEqual(len(comparison["captures"]), 2)
            self.assertEqual(len(comparison["captures"][0]["cells"]), 12)
            self.assertEqual(comparison["navigation"], {
                "switched": True, "restored": True, "restored_label": "命盘一"
            })
            self.assertTrue((root / comparison["captures"][1]["screen"]).is_file())
            self.assertTrue((root / comparison["captures"][1]["cells"][0]["enhanced_image"]).is_file())

        self.assertEqual(reader._toggle_disc.call_count, 2)
        self.assertEqual(reader.click.call_count, 2)

    def test_name_comparison_scans_names_only_and_reports_catalog_match_rates(self):
        import custom.action.agent_info_collector as collector

        first = np.zeros((1280, 720, 3), dtype=np.uint8)
        second = first.copy()
        second[221:447, 32:138] = 255
        frames = iter((first, second, first))
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.params = {"scan_single": False}
        reader.max_operators = 5
        reader.roi = ROI_CONFIGS["代号鸢"]
        reader.operators = {
            _operator_name_key("王粲"): {"name": "王粲"},
            _operator_name_key("陈登"): {"name": "陈登"},
        }
        reader.context = SimpleNamespace(run_task=Mock())
        reader._require_page = Mock()
        reader._ensure_running = Mock()
        reader.screenshot = Mock(side_effect=frames)
        reader.click = Mock()
        reader.ocr_text = Mock(side_effect=lambda image, roi: "王粲" if image is first else "陈豋")
        reader._horizontal_name_readings = Mock(
            side_effect=lambda image: ["王粲", "王粲"] if image is first else ["陈登", "陈登"]
        )

        with tempfile.TemporaryDirectory() as directory, patch.object(
            collector, "REPO_ROOT", Path(directory)
        ):
            self.assertTrue(reader.run_name_comparison())
            output = next(Path(directory).glob("AgentNameOcrComparison-*/report.json"))
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue((output.parent / "names/001.png").is_file())
            self.assertTrue((output.parent / "names/002.png").is_file())

        self.assertEqual(report["summary"]["samples"], 2)
        self.assertEqual(report["summary"]["maa_catalog_match_rate"], 0.5)
        self.assertEqual(report["summary"]["horizontal_catalog_match_rate"], 1.0)
        self.assertEqual(report["records"][0]["horizontal_fallback"]["resolved"], "王粲")
        self.assertEqual(
            report["records"][1]["horizontal_fallback"]["resolved"], "陈登"
        )
        self.assertEqual(reader._horizontal_name_readings.call_count, 2)
        self.assertEqual(reader.click.call_count, 2)
        self.assertEqual(reader.ocr_text.call_count, 2)

    def test_name_comparison_is_hidden_from_treasure_box(self):
        root = Path(__file__).resolve().parents[2]
        interface = json.loads((root / "assets/interface.json").read_text(encoding="utf-8"))
        cases = interface["option"]["百宝箱-模式"]["cases"]
        self.assertNotIn("对比密探姓名 OCR", [case["name"] for case in cases])
        collection = next(case for case in cases if case["name"] == "采集密探信息")
        self.assertEqual(
            collection["pipeline_override"]["密探采集对比模式配置"]["attach"],
            {"name_compare": False},
        )
        for resource in ("base", "zh_tw"):
            pipeline = json.loads(
                (root / f"assets/resource/{resource}/pipeline/agent_info_collector.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                pipeline["密探采集对比模式配置"]["attach"],
                {"name_compare": False},
            )

    def test_name_comparison_dispatch_skips_upload_flow(self):
        import custom.action.agent_info_collector as collector

        class Reader:
            def __init__(self, context, params, **kwargs):
                self.params = params

            def run_name_comparison(self):
                self_ran.append(self.params)
                return True

        self_ran = []
        nodes = {
            "密探采集对比模式配置": {"attach": {"name_compare": True}},
            "密探采集上报配置": {"attach": {"upload": True}},
        }
        context = SimpleNamespace(get_node_data=lambda name: nodes[name])
        argv = SimpleNamespace(custom_action_param={"resource": "base"})

        with (
            patch.object(collector, "_AgentInfoReader", Reader),
            patch.object(collector, "read_upload_settings") as upload_settings,
        ):
            result = AgentInfoCollector().run(context, argv)

        self.assertTrue(result.success)
        self.assertEqual(len(self_ran), 1)
        upload_settings.assert_not_called()

    def test_regular_collection_ignores_stale_name_comparison_param(self):
        import custom.action.agent_info_collector as collector

        class Reader:
            def __init__(self, context, params, **kwargs):
                self.params = params

            def run(self):
                runs.append(self.params)
                return True

            def run_name_comparison(self):
                raise AssertionError("comparison mode must stay disabled")

            def finish_uploads(self):
                pass

        runs = []
        context = SimpleNamespace(
            get_node_data=lambda name: (
                {"attach": {"name_compare": False}}
                if name == "密探采集对比模式配置"
                else {}
            )
        )
        argv = SimpleNamespace(custom_action_param={"name_compare": True})
        with patch.object(collector, "_AgentInfoReader", Reader):
            result = AgentInfoCollector().run(context, argv)

        self.assertTrue(result.success)
        self.assertEqual(len(runs), 1)
        self.assertFalse(runs[0]["name_compare"])

    def test_single_scan_publishes_current_without_switching_operator(self):
        from unittest.mock import Mock

        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.params = {"scan_single": True, "resume": False}
        reader.max_operators = 200
        reader.context = Mock()
        reader._require_page = Mock()
        reader.screenshot = Mock(return_value=object())
        main = {"name": "王粲", "operator_id": "char_001"}
        reader._read_main = Mock(return_value=main)
        reader.collect_current_from_main = Mock(return_value=main)
        reader._publish_checkpoint = Mock(
            side_effect=lambda records, record: records.append(record)
        )
        reader.click = Mock()

        self.assertTrue(reader.run())
        reader.collect_current_from_main.assert_called_once_with(main)
        reader._publish_checkpoint.assert_called_once()
        reader.click.assert_not_called()

    def test_awakened_badge_only_name_uses_disc_evidence(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.params = {"scan_single": True, "resume": False}
        reader.max_operators = 1
        reader.context = Mock()
        reader._require_page = Mock()
        reader.screenshot = Mock(return_value=object())
        reader.roi = ROI_CONFIGS["代号鸢"]
        steps = []

        def read_text(_image, roi):
            if roi == reader._roi_config["main_name"]:
                steps.append("original")
                return "觉醒"
            return ""

        def read_horizontal(_image, **kwargs):
            if kwargs.get("full_charset"):
                return []
            steps.append("horizontal")
            return ["觉醒", ""]

        reader.ocr_text = Mock(side_effect=read_text)
        reader._read_stat = Mock(return_value=None)
        reader._horizontal_name_readings = Mock(side_effect=read_horizontal)
        reader.operators = {
            "甘宁": {
                "id": "char_ganning",
                "name": "甘宁",
                "discs": [
                    {"ot_name": "坐享其成"},
                    {"ot_name": "同流合污"},
                ],
            }
        }
        configs = [{
            "slots": [
                {"position": "r1c1", "state": "inactive", "name": "坐享其成"},
                {"position": "r1c2", "state": "inactive", "name": "同流合污"},
            ]
        }]

        def collect_discs(_main):
            steps.append("disc")
            return configs

        reader._collect_discs = Mock(side_effect=collect_discs)
        reader._collect_details = Mock(return_value={})
        published = []
        reader._publish_checkpoint = Mock(
            side_effect=lambda records, record: (published.append(record), records.append(record))
        )

        with patch("custom.action.agent_info_collector.logger") as log:
            self.assertTrue(reader.run())
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0]["operator_id"], "char_ganning")
        self.assertEqual(published[0]["name"], "甘宁")
        self.assertTrue(published[0]["huaji"]["awakened"])
        self.assertEqual(steps[:3], ["original", "horizontal", "disc"])
        self.assertTrue(any(
            "horizontal=['觉醒', '']" in call.args[0]
            for call in log.bind.return_value.warning.call_args_list
        ))
        reader._collect_discs.assert_called_once()

    def test_awakened_badge_only_name_without_enough_disc_evidence_fails(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.params = {"scan_single": True, "resume": False}
        reader.max_operators = 1
        reader.context = Mock()
        reader._require_page = Mock()
        reader.screenshot = Mock(return_value=object())
        reader._read_main = Mock(return_value={
            "name": "",
            "name_raw": "觉醒",
            "operator_id": None,
            "_name_exact": False,
            "_operator_candidates": [],
        })
        reader.operators = {
            "甘宁": {
                "id": "char_ganning",
                "name": "甘宁",
                "discs": [{"ot_name": "坐享其成"}],
            }
        }
        reader._collect_discs = Mock(return_value=[{
            "slots": [{"state": "inactive", "name": "坐享其成"}]
        }])
        reader._publish_checkpoint = Mock()

        self.assertFalse(reader.run())
        reader._publish_checkpoint.assert_not_called()

    def test_partial_name_prefetches_discs_before_details(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.params = {"scan_single": True, "resume": False}
        reader.max_operators = 1
        reader.context = Mock()
        reader._require_page = Mock()
        reader.screenshot = Mock(return_value=object())
        reader._read_main = Mock(return_value={
            "name": "菜",
            "name_raw": "菜觉醒",
            "name_cleaned": "菜",
            "operator_id": None,
            "_name_exact": False,
            "_operator_candidates": [],
            "stats": {},
        })
        reader.operators = {
            "王粲": {
                "id": "char_wangcan",
                "name": "王粲",
                "discs": [{"ot_name": "同生共死"}, {"ot_name": "回合回复血量"}],
            }
        }
        steps = []

        def collect_discs(_main):
            steps.append("disc")
            return [{"slots": [
                {"position": "r1c1", "state": "active", "name": "同生共死"},
                {"position": "r1c2", "state": "inactive", "name": "回合回复血量"},
            ]}]

        def collect_details(_main):
            steps.append("details")
            return {}

        reader._collect_discs = Mock(side_effect=collect_discs)
        reader._collect_details = Mock(side_effect=collect_details)
        published = []
        reader._publish_checkpoint = Mock(
            side_effect=lambda records, record: (published.append(record), records.append(record))
        )

        self.assertTrue(reader.run())
        self.assertEqual(steps, ["disc", "details"])
        self.assertEqual(published[0]["name"], "王粲")
        reader._collect_discs.assert_called_once()

    def test_game_click_coordinates_are_independent(self):
        base_clicks = ROI_CONFIGS["代号鸢"]["clicks"]
        ruyuan_clicks = ROI_CONFIGS["如鸢"]["clicks"]

        self.assertIsNot(base_clicks, ruyuan_clicks)
        self.assertEqual(
            set(base_clicks),
            {
                "detail_entry",
                "detail_close",
                "huaji_entry",
                "huaji_back",
                "disc_entry",
                "disc_back",
                "disc_switch",
                "next_operator",
                "previous_operator",
            },
        )
        self.assertEqual(set(base_clicks), set(ruyuan_clicks))

    def test_detail_navigation_uses_selected_game_click_config(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.roi = {
            "clicks": {
                "detail_entry": (101, 202),
                "detail_close": (303, 404),
            }
        }
        image = object()
        pages = []
        clicks = []
        reader._require_page = lambda page: pages.append(page) or image
        reader.click = lambda point, current, settle_ms=0: clicks.append(point)
        reader._read_oddities = lambda current: {"攻击力": {"current": 1}}

        result = reader._collect_details({})

        self.assertEqual(pages, ["main", "detail", "main"])
        self.assertEqual(clicks, [(101, 202), (303, 404)])
        self.assertEqual(result, {"攻击力": {"current": 1}})

    def test_reader_initializes_batch_and_traversal_state(self):
        with patch.object(_AgentInfoReader, "_load_operators", return_value={"test": {"id": "test"}}):
            reader = _AgentInfoReader(
                SimpleNamespace(),
                {"resource": "base", "max_operators": 999, "scan_id": "batch-id"},
            )

        self.assertEqual(reader.max_operators, 300)
        self.assertEqual(reader.scan_id, "batch-id")
        self.assertEqual(reader.publish_sequence, 0)
        self.assertTrue(reader.operators)

    def test_each_checkpoint_gets_new_id_and_shares_frozen_document(self):
        import custom.action.agent_info_collector as collector

        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.publish_sequence = 0
        reader.scan_id = "batch-id"
        reader.scan_started_at = "2026-08-21T12:00:00+08:00"
        reader.game = "代号鸢"
        written = []
        uploaded = []
        exchange_records = []

        with tempfile.TemporaryDirectory() as directory:
            reader.params = {"output": str(Path(directory) / "report.json")}

            def build(records, scan_id, game, effective_at):
                return {
                    "records": [
                        {
                            "record_id": f"scan:{scan_id}",
                            "record_type": "operator_snapshot",
                            "entries": records,
                            "unmatched": [],
                        }
                    ],
                    "game": game,
                    "effective_at": effective_at,
                }

            with (
                patch.object(collector, "build_v3_document", side_effect=build),
                patch.object(collector, "discover_v3_schema", return_value=None),
                patch.object(collector, "validate_v3_document"),
                patch.object(
                    collector,
                    "write_v3_document",
                    side_effect=lambda document, path: written.append(copy.deepcopy(document)) or path,
                ),
                patch.object(
                    reader,
                    "_queue_upload_if_enabled",
                    side_effect=lambda document: uploaded.append(document),
                ),
            ):
                reader._publish_checkpoint(
                    exchange_records,
                    {"operator_id": "char_001", "name": "first"},
                )
                reader._publish_checkpoint(
                    exchange_records,
                    {"operator_id": "char_002", "name": "second"},
                )

        self.assertEqual(
            [item["records"][-1]["record_id"] for item in written],
            ["scan:batch-id-0001", "scan:batch-id-0002"],
        )
        self.assertEqual(len(written[0]["records"]), 1)
        self.assertEqual(len(written[1]["records"]), 2)
        self.assertEqual(len(uploaded[0]["records"]), 1)
        self.assertEqual(len(uploaded[1]["records"]), 1)
        self.assertEqual(written[0]["records"][0], uploaded[0]["records"][0])
        self.assertEqual(written[1]["records"][1], uploaded[1]["records"][0])
        self.assertEqual(len(written[0]["records"][0]["entries"]), 1)
        self.assertEqual(len(written[1]["records"][1]["entries"]), 1)

    def test_real_checkpoint_writes_and_resumes_only_v3_file(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.publish_sequence = 0
        reader.scan_id = "batch-id"
        reader.scan_started_at = "2026-08-21T12:00:00+08:00"
        reader.game = "代号鸢"
        records = []

        def source_record(operator_id, name):
            return {
                "operator_id": operator_id,
                "name": name,
                "name_raw": name,
                "stats": {},
                "oddities": {},
                "huaji": {},
                "disc_configs": None,
                "collection_debug": {"operator_match": "name"},
            }

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            reader.params = {"output": str(output), "upload": False}

            reader._publish_checkpoint(
                records,
                source_record("char_095_zhangyan", "张燕"),
            )
            reader._publish_checkpoint(
                records,
                source_record("char_084_chendengsp", "陈登·黍王"),
            )

            document = json.loads(output.read_text(encoding="utf-8"))
            resumed = reader._load_records()

            self.assertEqual(document["format"], "myshare-operator-exchange")
            self.assertEqual(len(document["records"]), 2)
            self.assertEqual(len(resumed), 2)
            self.assertFalse((Path(directory) / "report.raw.json").exists())

    def test_legacy_equipment_is_scrubbed_on_resume_write_and_publish(self):
        import custom.action.agent_info_collector as collector
        from custom.action import operator_growth_exchange as exchange

        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.publish_sequence = 0
        reader.scan_id = "resumed"
        reader.scan_started_at = "2026-08-21T12:00:00+08:00"
        reader.game = "代号鸢"
        reader.context = SimpleNamespace(get_node_data=lambda name: {
            "attach": {"token": "secret-token", "base_url": "http://example.test"}
        })

        def source_record(operator_id, name):
            return {
                "operator_id": operator_id, "name": name, "name_raw": name,
                "stats": {}, "oddities": {}, "huaji": {}, "disc_configs": None,
                "collection_debug": {"operator_match": "name"},
            }

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            reader.params = {"output": str(output), "upload": True}
            reader._upload_settings = inventory_reporting.UploadSettings("自动上报", "secret-token", "https://example.test")
            old_document = exchange.build_v3_document(
                [source_record("char_095_zhangyan", "张燕")], "old", "代号鸢"
            )
            old_entry = old_document["records"][0]["entries"][0]
            old_entry["equipped_star_stones"] = [{"type": "main1", "name": "天机"}]
            old_entry["section_status"]["equipment"] = "ready"
            old_entry["diagnostics"]["star_stones_by_loadout"] = [[{"name": "天机"}]]
            old_entry["diagnostics"]["disc_review"] = [{
                "index": 1, "config": {"slots": [{"state": "active", "name": "噢",
                                              "star_stones": {"main": {"name": "天机"}}}]}
            }]
            output.write_text(json.dumps(old_document, ensure_ascii=False), encoding="utf-8")

            resumed = reader._load_records()
            uploaded = []
            with (
                patch.object(uploads, "preview_v3_document", side_effect=lambda doc, *args: uploaded.append(copy.deepcopy(doc)) or {}),
                patch.object(uploads, "commit_v3_document", side_effect=lambda doc, *args: uploaded.append(copy.deepcopy(doc)) or {}),
            ):
                reader._publish_checkpoint(
                    resumed, source_record("char_084_chendengsp", "陈登·黍王")
                )
                reader.finish_uploads()

            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["records"]), 2)
            self.assertEqual(len(uploaded), 2)
            self.assertEqual(uploaded[0], uploaded[1])
            self.assertEqual(uploaded[0]["records"], [saved["records"][1]])
            retained = saved["records"][0]["entries"][0]
            self.assertEqual(retained["operator_id"], "char_095_zhangyan")
            self.assertEqual(retained["name"], "张燕")
            self.assertEqual(retained["section_status"]["basic"], "unavailable")
            self.assertEqual(retained["diagnostics"]["disc_review"][0]["config"]["slots"][0]["name"], "噢")
            for document in (saved, uploaded[0], uploaded[1]):
                encoded = json.dumps(document, ensure_ascii=False)
                for field in ('"equipped_star_stones"', '"equipment"', '"star_stones_by_loadout"', '"star_stones"'):
                    self.assertNotIn(field, encoded)

            # Direct preview/commit of a previously loaded v3 document uses the
            # same boundary, even without going through a new scan checkpoint.
            sent = []
            with patch.object(exchange, "_api_call", side_effect=lambda doc, *args: sent.append(copy.deepcopy(doc)) or {}):
                exchange.preview_v3_document(old_document, "http://example.test", "secret-token")
                exchange.commit_v3_document(old_document, "http://example.test", "secret-token")
            self.assertEqual(sent[0], sent[1])
            self.assertNotIn('"equipped_star_stones"', json.dumps(sent[0]))
            self.assertNotIn('"star_stones"', json.dumps(sent[0]))

    def test_commit_log_includes_redacted_response_details(self):
        import custom.action.agent_info_collector as collector

        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.params = {"upload": True, "commit": True}
        reader._upload_settings = inventory_reporting.UploadSettings("自动上报", "secret-token", "https://example.test")
        reader.context = SimpleNamespace(
            get_node_data=lambda name: {
                "attach": {
                    "token": "secret-token",
                    "base_url": "http://example.test",
                }
            }
        )
        document = {"records": [{"record_id": "scan:test", "entries": [{"operator_id": "char_001_test"}]}]}

        with (
            patch.object(uploads, "preview_v3_document", return_value={"data": {"accepted": 1}}),
            patch.object(
                uploads,
                "commit_v3_document",
                return_value={"data": {"accepted": 1, "warnings": ["secret-token"]}},
            ),
            patch.object(uploads, "logger") as log,
        ):
            reader._queue_upload_if_enabled(document)
            reader.finish_uploads()

        log.bind.assert_called_with(console=False)
        messages = "\n".join(str(call.args[0]) for call in log.bind.return_value.info.call_args_list)
        self.assertIn('"accepted":1', messages)
        self.assertIn("<redacted>", messages)
        self.assertNotIn("secret-token", messages)

    def test_preview_and_commit_retry_transport_with_identical_request(self):
        import ssl
        from urllib.error import URLError
        from custom.action import operator_growth_exchange as exchange

        document = {"records": [{"record_id": "scan:retry", "entries": [{"operator_id": "char_test"}]}]}
        for send in (exchange.preview_v3_document, exchange.commit_v3_document):
            for error in (URLError(TimeoutError("TLS handshake")), ssl.SSLEOFError("TLS EOF"), ConnectionResetError("reset"), TimeoutError("timeout")):
                with self.subTest(send=send.__name__, error=type(error).__name__):
                    response = Mock(status=200)
                    response.read.return_value = b'{"data":{"accepted":1}}'
                    response.__enter__ = Mock(return_value=response)
                    response.__exit__ = Mock(return_value=False)
                    with (patch.object(exchange, "validate_v3_document"),
                          patch.object(exchange.urllib_request, "urlopen", side_effect=[error, response]) as opened,
                          patch.object(exchange.time, "sleep") as sleep,
                          patch.object(exchange, "logger") as log):
                        self.assertEqual(send(document, "https://example.test", "secret-token"), {"data": {"accepted": 1}})
                    self.assertEqual(opened.call_count, 2)
                    self.assertIs(opened.call_args_list[0].args[0], opened.call_args_list[1].args[0])
                    self.assertEqual(json.loads(opened.call_args.args[0].data), document)
                    self.assertNotIn(b"secret-token", opened.call_args.args[0].data)
                    sleep.assert_called_once_with(0.5)
                    log.bind.assert_called_once_with(console=False)
                    log.bind.return_value.warning.assert_called_once()

    def test_transient_http_backoff_and_exhaustion(self):
        import io
        from urllib.error import HTTPError
        from custom.action import operator_growth_exchange as exchange

        for status, header, delays in ((503, "12", [5.0, 5.0]), (502, "-2", [0.5, 1.5]),
                                       (429, "1", [1.0, 1.5]), (408, "invalid", [0.5, 1.5])):
            for succeeds in (True, False):
                with self.subTest(status=status, succeeds=succeeds):
                    errors = [HTTPError("https://example.test", status, "busy", {"Retry-After": header},
                                        io.BytesIO(b"secret-token")) for _ in range(3)]
                    response = Mock(status=200)
                    response.read.return_value = b'{"accepted":1}'
                    response.__enter__ = Mock(return_value=response)
                    response.__exit__ = Mock(return_value=False)
                    attempts = errors[:2] + [response] if succeeds else errors
                    with (patch.object(exchange.urllib_request, "urlopen", side_effect=attempts) as opened,
                          patch.object(exchange.time, "sleep") as sleep):
                        args = ({}, "https://example.test", "secret-token", exchange.COMMIT_PATH)
                        if succeeds:
                            self.assertEqual(exchange._api_call(*args), {"accepted": 1})
                        else:
                            with self.assertRaises(exchange.ExchangeApiError) as caught:
                                exchange._api_call(*args)
                            self.assertIs(caught.exception.__cause__, errors[-1])
                            self.assertTrue(exchange.is_retryable_upload_error(caught.exception))
                            self.assertNotIn("secret-token", str(caught.exception))
                    self.assertEqual(sleep.call_args_list, [call(delay) for delay in delays])
                    self.assertEqual(opened.call_count, 3)
                    self.assertTrue(all(item.args[0] is opened.call_args.args[0] for item in opened.call_args_list))

    def test_cancel_during_http_status_backoff_preserves_failure(self):
        from custom.action import operator_growth_exchange as exchange

        response = Mock(status=503, headers={})
        response.read.return_value = b"secret-token"
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        cancel = Mock()
        cancel.wait.return_value = True
        with (patch.object(exchange.urllib_request, "urlopen", return_value=response) as opened,
              self.assertRaises(exchange.ExchangeApiError) as caught):
            exchange._api_call({}, "https://example.test", "secret-token", exchange.PREVIEW_PATH, cancel_event=cancel)
        opened.assert_called_once()
        cancel.wait.assert_called_once_with(0.5)
        self.assertEqual(caught.exception.__cause__.code, 503)
        self.assertNotIn("secret-token", str(caught.exception))

    def test_preview_and_commit_do_not_retry_permanent_http_or_business_errors(self):
        import io
        from urllib.error import HTTPError
        from custom.action import operator_growth_exchange as exchange

        document = {"records": [{"record_id": "scan:retry", "entries": [{"operator_id": "char_test"}]}]}
        for send in (exchange.preview_v3_document, exchange.commit_v3_document):
            for status in (400, 401, 403, 404, 409, 422, 200):
                with self.subTest(send=send.__name__, status=status):
                    code = "upload_rejected" if status == 200 else "upload_http_failed"
                    response = Mock(status=status)
                    response.read.return_value = b'{"data":{"rejected":1,"message":"secret-token"}}'
                    response.__enter__ = Mock(return_value=response)
                    response.__exit__ = Mock(return_value=False)
                    kwargs = {"return_value": response} if status in (200, 422) else {
                        "side_effect": HTTPError("https://example.test", status, "refused", {}, io.BytesIO(b"secret-token"))
                    }
                    with (patch.object(exchange, "validate_v3_document"),
                          patch.object(exchange.urllib_request, "urlopen", **kwargs) as opened,
                          patch.object(exchange.time, "sleep") as sleep):
                        with self.assertRaises(exchange.ExchangeApiError) as caught:
                            send(document, "https://example.test", "secret-token")
                    self.assertEqual(caught.exception.code, code)
                    self.assertFalse(exchange.is_retryable_upload_error(caught.exception))
                    self.assertNotIn("secret-token", str(caught.exception))
                    opened.assert_called_once()
                    sleep.assert_not_called()

    def test_http_failure_reason_uses_status_before_response_text(self):
        import custom.action.agent_info_collector as collector

        for status, reason in (
            (400, "上传数据未通过服务端校验"), (422, "上传数据未通过服务端校验"),
            (401, "连接码无效或已被删除；" + inventory_reporting.TOKEN_REQUIRED_HINT), (403, "连接码权限不足"),
            (404, "服务拒绝了本次请求（HTTP 404）"), (409, "数据状态冲突，未写入"),
            (429, "请求过于频繁"), (408, "服务暂时不可用"), (502, "服务暂时不可用"),
        ):
            with self.subTest(status=status):
                error = collector.ExchangeApiError(f"HTTP {status}: token", "upload_http_failed")
                self.assertIn(reason, collector._sync_failure_reason(error))

    def test_upload_transport_retry_has_only_one_final_chinese_failure_notice(self):
        import custom.action.agent_info_collector as collector
        from custom.action import operator_growth_exchange as exchange

        for succeeds in (True, False):
            with self.subTest(succeeds=succeeds):
                reader = _AgentInfoReader.__new__(_AgentInfoReader)
                reader.params = {"upload": True}
                reader._upload_settings = inventory_reporting.UploadSettings("自动上报", "secret-token", "https://example.test")
                reader.context = SimpleNamespace(get_node_data=lambda _: {"attach": {"token": "secret-token", "base_url": "https://example.test"}})
                document = {"records": [{"record_id": "scan:retry", "entries": [{"operator_id": "char_test"}]}]}
                response = Mock(status=200)
                response.read.return_value = b'{"data":{"accepted":1}}'
                response.__enter__ = Mock(return_value=response)
                response.__exit__ = Mock(return_value=False)
                attempts = [TimeoutError("first"), TimeoutError("second"), response if succeeds else TimeoutError("last")]
                cancel = Mock()
                cancel.is_set.return_value = cancel.wait.return_value = False
                with (patch.object(exchange, "validate_v3_document"),
                      patch.object(exchange.urllib_request, "urlopen", side_effect=attempts) as opened,
                      patch.object(uploads, "Event", return_value=cancel),
                      patch.object(exchange, "logger") as technical_log,
                      patch.object(uploads, "commit_v3_document", return_value={"data": {"accepted": 1}}) as commit,
                      patch.object(collector, "logger") as log):
                    reader._queue_upload_if_enabled(document)
                    reader.finish_uploads()
                self.assertEqual(opened.call_count, 3)
                self.assertEqual(cancel.wait.call_args_list, [call(0.5), call(1.5)])
                self.assertEqual(technical_log.bind.return_value.warning.call_count, 2)
                self.assertEqual(commit.call_count, int(succeeds))
                self.assertEqual(log.warning.call_count, int(not succeeds))
                if succeeds:
                    self.assertTrue(reader._console_progress["char_test"][0])
                else:
                    self.assertFalse(reader._console_progress["char_test"][0])
                    self.assertIn("同步到 YuanHub 失败：网络超时", log.warning.call_args.args[0])
                    self.assertNotIn("secret-token", log.warning.call_args.args[0])

    def test_finish_retries_only_failed_snapshot_once(self):
        import custom.action.agent_info_collector as collector

        for succeeds in (True, False):
            with self.subTest(succeeds=succeeds):
                reader = _AgentInfoReader.__new__(_AgentInfoReader)
                reader.params = {"upload": True, "output": "reports/box.json"}
                reader._upload_settings = inventory_reporting.UploadSettings("自动上报", "secret-token", "https://example.test")
                first = {"records": [{"record_id": "scan:a", "entries": [{"operator_id": "a", "name": "张闿"}]}]}
                second = {"records": [{"record_id": "scan:b", "entries": [{"operator_id": "b", "name": "陈登"}]}]}
                error = collector.ExchangeApiError("HTTP 503: busy", "upload_http_failed")
                ok = {"accepted": 1}
                with (patch.object(uploads, "preview_v3_document", return_value=ok),
                      patch.object(uploads, "commit_v3_document", side_effect=[error, ok, ok if succeeds else error]) as send,
                      patch.object(collector, "logger") as log):
                    reader._queue_upload_if_enabled(first)
                    first["records"][0]["entries"][0]["name"] = "改名"
                    reader._queue_upload_if_enabled(second)
                    reader.finish_uploads()
                sent = [item.args[0]["records"][0] for item in send.call_args_list]
                self.assertEqual([record["record_id"] for record in sent], ["scan:a", "scan:b", "scan:a"])
                self.assertEqual(sent[0], sent[2])
                self.assertEqual(reader._console_progress, {"a": (succeeds, False), "b": (True, False)})
                log.info.assert_any_call("正在重新同步本轮失败的 1 位密探…")
                if succeeds:
                    log.info.assert_any_call("已同步 张闿")
                    log.warning.assert_not_called()
                else:
                    log.warning.assert_called_once()
                    self.assertIn("张闿 同步到 YuanHub 失败：服务暂时不可用", log.warning.call_args.args[0])
                    self.assertIn("本地已保存至 box.json", log.warning.call_args.args[0])

    def test_no_entries_skips_upload_and_only_logs_skip_message(self):
        import custom.action.agent_info_collector as collector

        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.params = {"upload": True, "commit": True}
        reader._upload_settings = inventory_reporting.UploadSettings("自动上报", "secret-token", "https://example.test")
        with (
            patch.object(uploads, "preview_v3_document") as preview,
            patch.object(uploads, "commit_v3_document") as commit,
            patch.object(collector, "logger") as log,
        ):
            reader._queue_upload_if_enabled({"records": [{"record_id": "scan:test"}]})
            reader.finish_uploads()
            log.bind.assert_called_once_with(console=False)
            log.bind.return_value.info.assert_called_once_with("本次无已识别密探可上报，已跳过 YuanHub 上报")
            preview.assert_not_called()
            commit.assert_not_called()

    def test_external_stop_is_raised_cooperatively(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.context = SimpleNamespace(
            stop=False,
            tasker=SimpleNamespace(stopping=True, running=True),
        )
        with self.assertRaises(InterruptedError):
            reader._ensure_running()

    def test_record_key_prefers_operator_id_and_cleans_name(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        self.assertEqual(
            reader._record_key({"operator_id": "char_001", "name": "错误"}),
            "char_001",
        )
        self.assertEqual(reader._record_key({"name": "王粲觉醒"}), "王粲")

    def test_load_records_keeps_valid_checkpoint_records(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        with tempfile.TemporaryDirectory() as directory:
            reader.params = {"output": str(Path(directory) / "report.json")}
            output = Path(directory) / "report.json"
            output.write_text(
                '{"format":"myshare-operator-exchange","version":3,"records":['
                '{"record_type":"operator_snapshot","entries":['
                '{"operator_id":"char_001"}],"unmatched":[]},null,{}]}',
                encoding="utf-8",
            )
            self.assertEqual(
                reader._load_records(),
                [
                    {
                        "record_type": "operator_snapshot",
                        "entries": [{"operator_id": "char_001"}],
                        "unmatched": [],
                    }
                ],
            )

    def test_custom_output_is_the_only_checkpoint_file(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.params = {"output": "MyOperators.json"}

        self.assertEqual(reader._output_path().name, "MyOperators.json")
        self.assertFalse(hasattr(reader, "_checkpoint_path"))

    def test_local_filename_option_uses_separate_config_node(self):
        import json

        root = Path(__file__).resolve().parents[2]
        interface = json.loads((root / "assets/interface.json").read_text(encoding="utf-8"))
        no_case = next(
            case
            for case in interface["option"]["同步至YuanHub"]["cases"]
            if case["name"] == "No"
        )
        yes_case = next(
            case
            for case in interface["option"]["同步至YuanHub"]["cases"]
            if case["name"] == "Yes"
        )
        filename_option = interface["option"]["密探采集本地文件名"]

        self.assertIn("密探采集本地文件名", no_case["option"])
        self.assertEqual(
            filename_option["pipeline_override"]["密探采集本地文件配置"]["attach"]["output"],
            "{operator_report_filename}",
        )
        self.assertEqual(
            yes_case["pipeline_override"]["密探采集本地文件配置"]["attach"]["output"],
            "YuanHubMyBox.json",
        )
        for resource in ("base", "zh_tw"):
            pipeline = json.loads(
                (root / f"assets/resource/{resource}/pipeline/agent_info_collector.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                pipeline["密探采集本地文件配置"]["attach"]["output"],
                "AgentInfoReport.json",
            )

    def test_custom_action_merges_separate_runtime_config_nodes(self):
        import custom.action.agent_info_collector as collector

        captured = {}

        class Reader:
            def __init__(self, context, params, **kwargs):
                captured.update(params)

            def run(self):
                return True

            def finish_uploads(self):
                pass

        nodes = {
            "密探采集游戏版本配置": {"attach": {"game": "如鸢"}},
            "密探采集上报配置": {"attach": {"upload": False, "commit": True}},
            "密探采集本地文件配置": {"attach": {"output": "MyOperators.json"}},
        }
        context = SimpleNamespace(get_node_data=lambda name: nodes[name])
        argv = SimpleNamespace(custom_action_param={"resource": "zh_tw"})

        with patch.object(collector, "_AgentInfoReader", Reader):
            result = AgentInfoCollector().run(context, argv)

        self.assertTrue(result.success)
        self.assertEqual(
            captured,
            {
                "resource": "zh_tw",
                "game": "如鸢",
                "upload": False,
                "commit": True,
                "output": "MyOperators.json",
                "min_rarity": 3,
                "scan_limit": 0,
            },
        )

    def test_upload_uses_token_bound_account_report_name(self):
        import custom.action.agent_info_collector as collector

        captured = {}

        class Reader:
            def __init__(self, context, params, **kwargs):
                captured.update(params)

            def run(self):
                return True

            def finish_uploads(self):
                pass

        nodes = {
            "密探采集游戏版本配置": {"attach": {"game": "代号鸢"}},
            "密探采集上报配置": {"attach": {"upload": True, "commit": True}},
            "密探采集本地文件配置": {"attach": {"output": "shared.json"}},
        }
        context = SimpleNamespace(get_node_data=lambda name: nodes[name])
        argv = SimpleNamespace(custom_action_param={"resource": "base"})
        account = SimpleNamespace(id="acc_bird", name='大/小:鸟')

        with (
            patch.object(collector, "_AgentInfoReader", Reader),
            patch.object(collector, "read_upload_settings", return_value=object()),
            patch.object(collector, "get_bound_account", return_value=account),
        ):
            result = AgentInfoCollector().run(context, argv)

        self.assertTrue(result.success)
        self.assertEqual(
            captured["output"],
            "YuanHubMyBox-大_小_鸟-acc_bird.json",
        )

    def test_summary_lists_first_ten_unsynced_names_and_account_file(self):
        import custom.action.agent_info_collector as collector

        reader = Mock(_failure_diagnostics=None, _rarity_skipped=set())
        reader.run.return_value = True
        reader._console_progress = {i: (i == 0, False) for i in range(12)}
        reader._console_names = {i: f"密探{i}" for i in range(12)}
        context = SimpleNamespace(get_node_data=lambda name: {"attach": {"upload": True}} if name == "密探采集上报配置" else {})
        settings = inventory_reporting.UploadSettings("自动上报", "test-code", "https://example.test")
        with (patch.object(collector, "_AgentInfoReader", return_value=reader),
              patch.object(collector, "read_upload_settings", return_value=settings),
              patch.object(collector, "get_bound_account", return_value=SimpleNamespace(id="acc_test", name="测试")),
              patch.object(collector, "start_diagnostics", return_value=None),
              patch.object(collector, "logger") as log):
            result = AgentInfoCollector().run(context, SimpleNamespace(custom_action_param={}))
        self.assertTrue(result.success)
        log.info.assert_any_call("采集完成：共 12 位，已同步 1 位，需核对 0 位")
        warning = log.warning.call_args.args[0]
        self.assertIn("未同步密探：" + "、".join(f"密探{i}" for i in range(1, 11)) + "等 11 位", warning)
        self.assertIn("YuanHubMyBox-测试-acc_test.json", warning)
        self.assertIn("「仅当前一位」补扫", warning)
        self.assertIn("YuanHub 密探名册导入", warning)

    def test_upsert_exchange_record_replaces_checkpoint_in_place(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        records = [
            {
                "record_id": "scan:old-1",
                "record_type": "operator_snapshot",
                "entries": [{"operator_id": "char_001"}],
                "unmatched": [],
            },
            {
                "record_id": "scan:old-2",
                "record_type": "operator_snapshot",
                "entries": [{"operator_id": "char_002"}],
                "unmatched": [],
            },
        ]
        replacement = {
            "record_id": "scan:new-1",
            "record_type": "operator_snapshot",
            "entries": [{"operator_id": "char_001"}],
            "unmatched": [],
        }

        self.assertTrue(reader._upsert_exchange_record(records, replacement))
        self.assertEqual(records[0], replacement)
        self.assertEqual(records[1]["entries"][0]["operator_id"], "char_002")

        new_record = {
            "record_id": "scan:new-3",
            "record_type": "operator_snapshot",
            "entries": [{"operator_id": "char_003"}],
            "unmatched": [],
        }
        self.assertFalse(reader._upsert_exchange_record(records, new_record))
        self.assertEqual(records[-1], new_record)

    def test_upsert_replaces_same_operator_after_disc_identity_correction(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        ordinary = {
            "record_type": "operator_snapshot",
            "entries": [
                {
                    "operator_id": "char_013_chendeng",
                    "diagnostics": {"collection_debug": {"name_raw": "陈登觉醒"}},
                }
            ],
            "unmatched": [],
        }
        wrong_sp = {
            "record_type": "operator_snapshot",
            "entries": [
                {
                    "operator_id": "char_013_chendeng",
                    "diagnostics": {"collection_debug": {"name_raw": "陈登泰王"}},
                }
            ],
            "unmatched": [],
        }
        records = [ordinary, wrong_sp]
        corrected = {
            "record_type": "operator_snapshot",
            "entries": [
                {
                    "operator_id": "char_084_chendengsp",
                    "diagnostics": {
                        "collection_debug": {
                            "operator_match": "disc",
                            "name_raw": "陈登泰王",
                            "name_match_operator_id": "char_013_chendeng",
                        }
                    },
                }
            ],
            "unmatched": [],
        }

        self.assertTrue(reader._upsert_exchange_record(records, corrected))
        self.assertEqual(records, [ordinary, corrected])

    def test_operator_name_removes_awakened_badge(self):
        self.assertEqual(_clean_operator_name("王粲觉醒"), "王粲")
        self.assertEqual(_clean_operator_name("王粲已覺醒"), "王粲")
        self.assertEqual(_clean_operator_name("贾翊觉醒"), "贾翊")
        self.assertTrue(_has_awakened_badge("王粲覺醒"))
        self.assertFalse(_has_awakened_badge("王粲"))
        self.assertTrue(_is_pending_awaken_layout("五星 待覺醒"))
        self.assertTrue(_is_max_huaji_layout("已進階至最高等級"))
        self.assertFalse(_is_max_huaji_layout("化極"))
        self.assertEqual(_operator_name_key("史子眇·赴烛觉醒"), "史子眇赴烛")

    def test_sp_name_without_middle_dot_prefers_full_operator_name(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.operators = {
            _operator_name_key("史子眇"): {
                "id": "char_023_shizimiao",
                "name": "史子眇",
            },
            _operator_name_key("史子眇·赴烛"): {
                "id": "char_085_shizimiaosp",
                "name": "史子眇·赴烛",
            },
            _operator_name_key("陈登"): {
                "id": "char_013_chendeng",
                "name": "陈登",
            },
            _operator_name_key("陈登·黍王"): {
                "id": "char_084_chendengsp",
                "name": "陈登·黍王",
            },
        }

        self.assertEqual(
            reader._operator_for_name("史子眇赴烛")["id"],
            "char_085_shizimiaosp",
        )
        self.assertEqual(
            reader._operator_for_name("陈登黍王觉醒")["id"],
            "char_084_chendengsp",
        )

    def test_unique_sp_discs_override_truncated_base_operator_name(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.operators = {
            _operator_name_key("陈登"): {
                "id": "char_013_chendeng",
                "name": "陈登",
                "discs": [{"ot_name": "初始能量+1"}],
            },
            _operator_name_key("陈登·黍王"): {
                "id": "char_084_chendengsp",
                "name": "陈登·黍王",
                "discs": [
                    {"ot_name": "初始能量+1"},
                    {"ot_name": "时和岁丰"},
                    {"ot_name": "雨顺物康"},
                    {"ot_name": "积善馀庆"},
                ],
            },
        }
        configs = [
            {
                "available": True,
                "slots": [
                    {"state": "active", "name": "初始能量+1"},
                    {"state": "active", "name": "时和岁丰"},
                    {"state": "active", "name": "积善馀庆"},
                ],
            },
            {
                "available": True,
                "slots": [{"state": "active", "name": "雨顺物康"}],
            },
        ]
        huaji_operator_ids = []
        reader._collect_details = lambda main: {}
        reader._collect_discs = lambda main: configs
        reader._resolve_locked_disc_names = lambda current, operator: None
        reader._collect_huaji = lambda record: (
            huaji_operator_ids.append(record.get("operator_id"))
            or {"layout": "sp", "stars": 3, "nodes": [], "awakened": False}
        )

        record = reader.collect_current_from_main(
            {
                "operator_id": "char_013_chendeng",
                "name": "陈登",
                "name_raw": "陈登泰王",
                "name_cleaned": "陈登泰王",
                "operator_lookup": True,
                "_operator_match": "name",
                "_operator_candidates": [],
                "stats": {},
            }
        )

        self.assertEqual(record["operator_id"], "char_084_chendengsp")
        self.assertEqual(record["name"], "陈登·黍王")
        self.assertEqual(record["collection_debug"]["operator_match"], "disc")
        self.assertEqual(
            record["collection_debug"]["name_match_operator_id"],
            "char_013_chendeng",
        )
        self.assertEqual(huaji_operator_ids, ["char_084_chendengsp"])

    def test_fuzzy_name_waits_for_unique_disc_confirmation(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.operators = {
            "贾诩": {
                "id": "char_jiaxu",
                "name": "贾诩",
                "discs": [
                    {"ot_name": "冷酷毒计", "desp": "我方全体的技能增伤提升"},
                    {"ot_name": "技能伤害大幅增加", "desp": "技能系数增加20%"},
                ],
            },
            "贾南": {
                "id": "char_jianan",
                "name": "贾南",
                "discs": [
                    {"ot_name": "南风", "desp": "受到攻击时回复能量"},
                    {"ot_name": "技能伤害大幅增加", "desp": "技能系数增加40%"},
                ],
            },
        }

        self.assertIsNone(reader._operator_for_name("贾翊觉醒"))
        self.assertIsNone(reader._operator_for_name("贾"))
        candidates = reader._fuzzy_operator_candidates("贾翊觉醒")
        self.assertEqual(
            {candidate["operator_id"] for candidate in candidates},
            {"char_jiaxu", "char_jianan"},
        )
        main = {
            "name_raw": "贾翊觉醒",
            "_operator_candidates": candidates,
        }
        confirmed = reader._confirm_operator_from_discs(
            main,
            [
                {
                    "slots": [
                        {
                            "state": "active",
                            "name": "冷酷毒计",
                        }
                    ]
                }
            ],
        )
        self.assertEqual(confirmed["id"], "char_jiaxu")

    def test_disc_ocr_typo_is_normalised_without_claiming_unique_owner(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.operators = {
            name: {"id": operator_id, "name": name, "discs": [
                {"ot_name": "初始能量+3", "aliases": ["初是能量+3"]},
            ]}
            for name, operator_id in (("荀攸", "char_074_xunyou"), ("陈登·黍王", "char_084_chendengsp"))
        }
        for raw in ("初是能量+3", "初始能量+3", "初始能量＋３"):
            with self.subTest(raw=raw):
                self.assertEqual(reader._known_disc_name(raw), "初始能量+3")
                self.assertIsNone(reader._unique_operator_for_disc_name(raw))
        self.assertIsNone(reader._known_disc_name("初是能量+30"))

    def test_disc_aliases_work_for_collection_without_bypassing_identity_checks(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        xunyou = {"id": "char_074_xunyou", "name": "荀攸", "discs": [
            {"ot_name": "于无声处", "aliases": ["专属错读甲", "专属错读乙", "共享错读"]},
        ]}
        reader.operators = {"荀攸": xunyou, "陈登": {"id": "char_013_chendeng", "discs": [
            {"ot_name": "初始能量+2", "aliases": ["共享错读"]},
        ]}}
        for raw in ("专属错读甲", "专属错读乙"):
            with self.subTest(raw=raw):
                self.assertEqual(reader._known_disc_name(raw), "于无声处")
                self.assertEqual(reader._unique_operator_for_disc_name(raw), xunyou)
                self.assertEqual(reader._disc_slot_from_text("r1c1", raw)["name"], "于无声处")
        self.assertIsNone(reader._known_disc_name("共享错读"))
        self.assertIsNone(reader._unique_operator_for_disc_name("共享错读"))
        self.assertIsNone(reader._confirm_operator_from_discs({"name_raw": "未知"}, [{"slots": [
            {"state": "active", "name": "专属错读甲"},
            {"state": "active", "name": "专属错读乙"},
        ]}]))
        reader.operators["陈登"]["discs"].append({"ot_name": "于无声处"})
        self.assertIsNone(reader._unique_operator_for_disc_name("专属错读甲"))

    def test_shared_disc_name_cannot_confirm_fuzzy_operator(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.operators = {
            "贾诩": {
                "id": "char_jiaxu",
                "name": "贾诩",
                "discs": [
                    {"ot_name": "技能伤害大幅增加", "desp": "技能系数增加20%"}
                ],
            },
            "贾南": {
                "id": "char_jianan",
                "name": "贾南",
                "discs": [
                    {"ot_name": "技能伤害大幅增加", "desp": "技能系数增加40%"}
                ],
            },
        }
        main = {
            "name_raw": "贾翊",
            "_operator_candidates": reader._fuzzy_operator_candidates("贾翊"),
        }

        self.assertIsNone(
            reader._confirm_operator_from_discs(
                main,
                [
                    {
                        "slots": [
                            {"state": "active", "name": "技能伤害大幅增加"},
                            {
                                "state": "locked",
                                "unlock_description": "技能系数增加20%",
                            },
                        ]
                    }
                ],
            )
        )

    def test_two_unique_inactive_discs_confirm_without_name_candidate(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.operators = {
            "甘宁": {
                "id": "char_ganning",
                "name": "甘宁",
                "discs": [
                    {"ot_name": "坐享其成", "desp": "description one"},
                    {"ot_name": "同流合污", "desp": "description two"},
                ],
            },
            "张辽": {
                "id": "char_zhangliao",
                "name": "张辽",
                "discs": [
                    {"ot_name": "无路可退", "desp": "description three"}
                ],
            },
        }
        main = {"name_raw": "北", "_operator_candidates": []}
        configs = [
            {
                "slots": [
                    {"state": "inactive", "name": "坐享其成"},
                    {"state": "inactive", "name": "同流合污"},
                ]
            }
        ]

        confirmed = reader._confirm_operator_from_discs(main, configs)

        self.assertEqual(confirmed["id"], "char_ganning")

    def test_one_unique_disc_cannot_override_unmatched_name(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.operators = {
            "甘宁": {
                "id": "char_ganning",
                "name": "甘宁",
                "discs": [{"ot_name": "坐享其成", "desp": "description"}],
            }
        }

        self.assertIsNone(
            reader._confirm_operator_from_discs(
                {"name_raw": "觉", "_operator_candidates": []},
                [{"slots": [{"state": "inactive", "name": "坐享其成"}]}],
            )
        )

    def test_disc_scan_keeps_known_inactive_cells_without_clicking(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.current_page = "disc"
        reader.operators = {
            "甘宁": {
                "id": "char_ganning",
                "name": "甘宁",
                "discs": [
                    {"ot_name": "坐享其成", "desp": "description one"},
                    {"ot_name": "同流合污", "desp": "description two"},
                ],
            }
        }
        image = object()
        reader.screenshot = lambda: image
        cell_text = {
            DISC_CELLS[0][1]: "坐享其成",
            DISC_CELLS[1][1]: "同流合污",
        }
        reader.ocr_text = lambda current, roi: (
            "命盘一" if roi == (180, 142, 101, 42) else cell_text.get(roi, "")
        )
        reader.click = lambda *args, **kwargs: self.fail(
            "inactive disc cells should not be clicked"
        )

        result = reader._scan_disc_config(None)

        self.assertEqual(
            [(slot["position"], slot["state"], slot["name"]) for slot in result["slots"]],
            [
                (DISC_CELLS[0][0], "inactive", "坐享其成"),
                (DISC_CELLS[1][0], "inactive", "同流合污"),
            ],
        )

    def test_active_disc_uses_overview_without_detail_click_or_screenshot(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.current_page = "disc"
        reader.screenshot = Mock(return_value=object())
        reader._sleep_checked = Mock()
        reader.ocr_text = lambda current, roi: (
            "命盘一" if roi == (180, 142, 101, 42)
            else "攻击力大幅提升 生效中" if roi == DISC_CELLS[0][1] else ""
        )
        reader.click = lambda *args, **kwargs: self.fail("active disc must not open detail")

        result = reader._scan_disc_config(None)

        self.assertEqual(reader.screenshot.call_count, 3)
        self.assertEqual(result["label"], "命盘一")
        self.assertEqual(result["slots"], [
            {"position": DISC_CELLS[0][0], "state": "active", "name": "攻击力大幅提升"}
        ])
        self.assertEqual(result["signature"], ((DISC_CELLS[0][0], "active", "攻击力大幅提升"),))

    def test_active_disc_reads_name_from_middle_band(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.current_page = "disc"
        image = object()
        reader.screenshot = Mock(return_value=image)
        reader.operators = {}
        reader.click = Mock()
        cell_roi = DISC_CELLS[0][1]
        name_roi = reader._disc_name_roi(cell_roi)

        def ocr_text(current, roi):
            if roi == (180, 142, 101, 42):
                return "命盘一"
            if roi == cell_roi:
                return "应龙之盾生效中0O"
            if roi == name_roi:
                return "应龙之盾"
            return ""

        reader.ocr_text = Mock(side_effect=ocr_text)
        result = reader._scan_disc_config(None)

        self.assertEqual(name_roi, (18, 258, 164, 70))
        self.assertEqual(result["slots"], [
            {"position": "r1c1", "state": "active", "name": "应龙之盾", "cell_name": "应龙之盾0O"}
        ])
        reader.ocr_text.assert_any_call(image, cell_roi)
        reader.ocr_text.assert_any_call(image, name_roi)
        reader.click.assert_not_called()

    def test_locked_disc_is_collected_as_active_without_star_scan(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.current_page = "disc"
        operator = {
            "id": "char_ganning",
            "name": "甘宁",
            "discs": [{"ot_name": "坐享其成", "desp": "description one"}],
        }
        reader.operators = {"甘宁": operator}
        overview, panel = object(), object()
        reader.screenshot = Mock(side_effect=[overview, overview, overview, panel])
        reader.poll_interval_ms = 100
        reader._sleep_checked = Mock()
        calls = []
        detail_ocr = []

        def ocr_text(current, roi):
            if roi == (180, 142, 101, 42):
                return "命盘一"
            if roi == DISC_CELLS[0][1]:
                return "可解锁"
            return ""

        def ocr(current, roi):
            detail_ocr.append((current, roi))
            if current is overview:
                return None
            return SimpleNamespace(filtered_results=[
                SimpleNamespace(text="解锁即获得：description one", box=(100, 930, 300, 30)),
            ])

        reader.ocr_text = ocr_text
        reader.ocr = ocr
        reader.click = lambda point, current, settle_ms=0: calls.append(point)

        result = reader._scan_disc_config(operator)

        self.assertEqual(len(result["slots"]), 1)
        self.assertEqual(
            result["slots"][0],
            {
                "position": DISC_CELLS[0][0],
                "state": "active",
                "locked": True,
                "name": "坐享其成",
                "unlock_description": "descriptionone",
            },
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(reader.screenshot.call_count, 4)
        self.assertEqual(detail_ocr, [(overview, (100, 900, 600, 220)), (panel, (100, 900, 600, 220))])
        self.assertNotIn("star_stones", result["slots"][0])

    def test_locked_disc_description_ignores_ocr_punctuation(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        operator = {
            "id": "char_114_chenji",
            "name": "陈纪",
            "discs": [
                {
                    "ot_name": "言不务华",
                    "desp": "【书刀】获得额外效果：攻击力提升60%，回合结束时攻击力降低20%（3回合）",
                }
            ],
        }

        self.assertEqual(
            reader._lookup_disc(
                operator,
                "【书刀】获得额外效果:攻击力提升60%。回合结束时攻击力降低20%(3回合)",
            ),
            "言不务华",
        )

    def test_locked_disc_description_alias_resolves_to_canonical_name(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        operator = {"id": "test", "discs": [{
            "ot_name": "标准命盘", "desp": "原始描述",
            "desp_aliases": [None, 3, "", " ", "攻击提升60%"],
        }]}
        configs = [{"slots": [{
            "position": "r1c1", "state": "active", "locked": True,
            "name": None, "unlock_description": "攻击提升60％",
        }]}]

        self.assertEqual(reader._lookup_disc(operator, "攻击提升60％"), "标准命盘")
        reader._resolve_locked_disc_names(configs, operator)

        self.assertEqual(configs[0]["slots"][0]["name"], "标准命盘")
        self.assertEqual(configs[0]["signature"], (("r1c1", "active", "标准命盘"),))

    def test_huaji_readiness_accepts_normal_and_awakened_pages(self):
        import json

        resource_root = Path(__file__).resolve().parents[2] / "assets/resource"
        for resource in ("base", "zh_tw"):
            path = resource_root / resource / "pipeline/agent_info_collector.json"
            with path.open(encoding="utf-8") as handle:
                node = json.load(handle)["密探信息采集-化极界面就绪"]
                recognition = node["recognition"]
                branches = recognition["param"]["any_of"]
            self.assertEqual(recognition["type"], "Or")
            expected = [branch["expected"] for branch in branches]
            self.assertEqual(_normalise(expected[0]), "化极")
            self.assertEqual(_normalise(expected[1]), "已觉醒")
            self.assertEqual(_normalise(expected[2]), "待觉醒")
            self.assertEqual(_normalise(expected[3]), "最高等级")
            self.assertEqual(branches[0]["roi"], [430, 1070, 260, 100])
            self.assertEqual(branches[1]["roi"], [0, 800, 720, 480])
            self.assertEqual(branches[2]["roi"], [150, 800, 420, 110])
            self.assertEqual(branches[3]["roi"], [180, 900, 420, 180])
            self.assertEqual(node["pre_delay"], 500)

    def test_awakened_name_skips_huaji_page(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader._require_page = lambda page: self.fail(
            f"awakened operator should not open {page} page"
        )
        reader.click = lambda *args, **kwargs: self.fail(
            "awakened operator should not click the huaji entry"
        )

        result = reader._collect_huaji({"name_raw": "王粲已覺醒"})

        self.assertEqual(result["layout"], "awakened")
        self.assertEqual(result["stars"], 5)
        self.assertEqual(result["nodes"], [])
        self.assertTrue(result["awakened"])

    def test_max_huaji_text_is_reported_as_awakened(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        pages = []
        image = object()
        reader._require_page = lambda page: pages.append(page) or image
        reader.click = lambda *args, **kwargs: None
        reader.ocr = lambda *args, **kwargs: None
        reader.ocr_text = lambda current, roi: (
            "已进阶至最高等级" if roi == HUAJI_MAX_ROI else ""
        )

        result = reader._collect_huaji({"name_raw": "毛玠"})

        self.assertEqual(pages, ["main", "huaji", "main"])
        self.assertEqual(
            result,
            {
                "layout": "awakened",
                "stars": 5,
                "nodes": [],
                "awakened": True,
            },
        )

    def test_blue_max_huaji_exports_four_stars_without_awakening(self):
        from custom.action.operator_growth_exchange import _star_level, set_operator_catalog

        set_operator_catalog({"OPERATORS": [{"id": "blue-test", "name": "测试蓝卡", "rarity": 3}]})
        for game in ("如鸢", "代号鸢"):
            with self.subTest(game=game):
                reader = _AgentInfoReader.__new__(_AgentInfoReader)
                reader.roi = ROI_CONFIGS[game]
                reader._require_page = Mock(return_value=object())
                reader.click = Mock()
                reader.ocr = Mock(return_value=None)
                reader.ocr_text = Mock(side_effect=lambda image, roi: (
                    "已進階至最高等級" if roi == reader.roi["huaji_max"] else ""
                ))
                huaji = reader._collect_huaji({"operator_id": "blue-test", "name_raw": "测试蓝卡"})
                self.assertEqual(huaji, {"layout": "max", "stars": 4, "nodes": [], "awakened": False})
                self.assertEqual(_star_level({"operator_id": "blue-test", "huaji": huaji}), ("ready", 19))

    def test_regular_huaji_counts_blue_and_gold_stars_at_their_own_centers(self):
        import custom.action.agent_info_collector as collector

        cases = (
            (3, "huaji_blue_stars", ((278, 862), (332, 862), (385, 862), (438, 862)), 3),
            (5, "huaji_stars", ((254, 862), (306, 862), (359, 862), (412, 862), (465, 862)), 5),
        )
        for game in ("代号鸢", "如鸢"):
            for rarity, group, centers, expected_stars in cases:
                with self.subTest(game=game, rarity=rarity):
                    reader = _AgentInfoReader.__new__(_AgentInfoReader)
                    reader.roi = ROI_CONFIGS[game]
                    self.assertEqual(reader.roi[group], centers)
                    image = np.zeros((1280, 720, 3), dtype=np.uint8)
                    for x, y in centers[:expected_stars]:
                        # Real lit stars are about 37px wide; a 25px block keeps the
                        # neighbouring-centre overlap that caused the blue miscount.
                        image[y - 12:y + 13, x - 12:x + 13] = (0, 200, 255)
                    reader._require_page = Mock(return_value=image)
                    reader.click = Mock()
                    reader.ocr = Mock(return_value=None)
                    reader.ocr_text = Mock(return_value="")

                    with (
                        patch.object(collector, "_operator_rarity", return_value=rarity),
                        patch.object(collector, "logger") as log,
                    ):
                        huaji = reader._collect_huaji({"operator_id": f"rarity-{rarity}", "name_raw": "测试"})

                    self.assertEqual(huaji["layout"], "regular")
                    self.assertEqual(huaji["stars"], expected_stars)
                    log.bind.assert_called_once_with(console=False)
                    message = log.bind.return_value.debug.call_args.args[0]
                    self.assertIn(f"group={group}", message)
                    self.assertIn(f"stars={expected_stars}", message)
                    if rarity == 3:
                        self.assertEqual(sum(
                            collector._gold_ratio(image, center) > 0.035
                            for center in reader.roi["huaji_stars"]
                        ), 4)
                        self.assertIn("gold_ratios=[0.309, 0.309, 0.309, 0.000]", message)

    def test_blue_advance_layout_counts_left_group_at_blue_centers(self):
        import custom.action.agent_info_collector as collector
        from custom.action.operator_growth_exchange import _star_level

        for game in ("代号鸢", "如鸢"):
            with self.subTest(game=game):
                reader = _AgentInfoReader.__new__(_AgentInfoReader)
                reader.roi = ROI_CONFIGS[game]
                centers = reader.roi["huaji_blue_advance_stars"]
                self.assertEqual(centers, ((128, 862), (182, 862), (235, 862), (289, 862)))
                image = np.zeros((1280, 720, 3), dtype=np.uint8)
                # All nodes active: the page shows current stars (2 of 4) >> next stars.
                for x, y in centers[:2]:
                    image[y - 12:y + 13, x - 12:x + 13] = (0, 200, 255)
                reader._require_page = Mock(return_value=image)
                reader.click = Mock()
                reader.ocr = Mock(return_value=None)
                reader.ocr_text = Mock(return_value="")

                with (
                    patch.object(collector, "_operator_rarity", return_value=3),
                    patch.object(collector, "logger"),
                ):
                    huaji = reader._collect_huaji({"operator_id": "blue-test", "name_raw": "测试"})

                self.assertEqual(huaji["layout"], "regular")
                self.assertEqual(huaji["stars"], 2)
                self.assertTrue(all(node["active"] for node in huaji["nodes"]))
                self.assertEqual(_star_level({"operator_id": "blue-test", "huaji": huaji}), ("ready", 12))
                # The gold left-group centres straddle blue stars and read one extra.
                self.assertEqual(collector._regular_huaji_advance_state(image, reader.roi["huaji_sp_stars"])["stars"], 3)

    def test_awakened_huaji_status_survives_truncated_name_ocr(self):
        from custom.action.operator_growth_exchange import _star_level

        for name in ("干觉", "华华仁"):
            with self.subTest(name=name):
                reader = _AgentInfoReader.__new__(_AgentInfoReader)
                reader.roi = ROI_CONFIGS["代号鸢"]
                reader._require_page = Mock(return_value=object())
                reader.click = Mock()
                reader.ocr = Mock(return_value=None)
                reader.ocr_text = Mock(side_effect=lambda image, roi: (
                    "已觉醒" if roi == HUAJI_MAX_ROI else "C"
                    if roi == reader.roi["huaji_action"] else ""
                ))
                with patch("custom.action.agent_info_collector._gold_ratio", return_value=0):
                    huaji = reader._collect_huaji({"name_raw": name})
                self.assertTrue(huaji["awakened"])
                self.assertEqual(_star_level({"huaji": huaji}), ("ready", 31))

    def test_pending_awaken_is_not_reported_as_awakened(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.roi = ROI_CONFIGS["代号鸢"]
        reader._require_page = Mock(return_value=object())
        reader.click = Mock()
        reader.ocr = Mock(return_value=None)
        reader.ocr_text = Mock(return_value="待觉醒")
        self.assertFalse(reader._collect_huaji({"name_raw": "华佗"})["awakened"])

    def test_page_transition_uses_pipeline_readiness_node_once(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        reader.current_page = None
        calls = []
        screenshot = object()
        reader._run_task = lambda name: calls.append(name) or True
        reader.screenshot = lambda: screenshot

        self.assertIs(reader._wait_for_page("detail"), screenshot)
        self.assertIs(reader._wait_for_page("detail"), screenshot)
        self.assertEqual(calls, [PAGE_NODES["detail"]])

    def test_ratio_accepts_percent_before_slash(self):
        self.assertEqual(_ratio("治疗加成15%/15%"), (15, 15))
        self.assertEqual(_ratio("攻击力0/500"), (0, 500))

    def test_oddity_rows_use_fixed_primary_labels_and_whitelisted_third_label(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        values = {
            ODDITY_ROWS[0]["value_roi"]: "0/500",
            ODDITY_ROWS[1]["value_roi"]: "0/2600",
            ODDITY_ROWS[2]["value_roi"]: "15%/15%",
            ODDITY_ROWS[2]["label_roi"]: "治療加成",
        }
        reader.ocr_text = lambda image, roi: values.get(roi, "ignored")

        self.assertEqual(
            reader._read_oddities(object()),
            {
                "攻击力": {"current": 0, "max": 500},
                "生命值": {"current": 0, "max": 2600},
                "治疗加成": {"current": 15, "max": 15},
            },
        )

    def test_unknown_third_oddity_label_does_not_become_garbage_key(self):
        reader = _AgentInfoReader.__new__(_AgentInfoReader)
        values = {
            ODDITY_ROWS[0]["value_roi"]: "0/500",
            ODDITY_ROWS[1]["value_roi"]: "0/2600",
            ODDITY_ROWS[2]["value_roi"]: "6/15",
            ODDITY_ROWS[2]["label_roi"]: ".",
        }
        reader.ocr_text = lambda image, roi: values.get(roi, "")

        result = reader._read_oddities(object())

        self.assertIn("field_3", result)
        self.assertNotIn(".", result)

    def test_normalise_converts_traditional_unlock_text(self):
        self.assertEqual(
            _normalise("解鎖即獲得：自身提供的治療效果提升10％"),
            "解锁即获得:自身提供的治疗效果提升10%",
        )

    def test_unlock_description_drops_material_prompt(self):
        from custom.action.agent_info_collector import _unlock_description

        self.assertEqual(
            _unlock_description("自身提供的治疗效果提升10%消耗材料可以解锁"),
            "自身提供的治疗效果提升10%",
        )

    def test_huaji_nodes_only_contain_index_and_active(self):
        import numpy as np

        nodes = _huaji_nodes(np.zeros((1280, 720, 3), dtype=np.uint8))
        self.assertEqual(len(nodes), 5)
        self.assertTrue(all(set(node) == {"index", "active"} for node in nodes))

    def test_regular_huaji_advance_preview_is_read_as_three_five(self):
        from custom.action.agent_info_collector import HUAJI_SP_STAR_CENTERS_LEFT

        image = np.zeros((1280, 720, 3), dtype=np.uint8)
        for x, y in HUAJI_SP_STAR_CENTERS_LEFT[:3]:
            image[y - 5:y + 6, x - 5:x + 6] = (0, 200, 255)
        state = _regular_huaji_advance_state(image)
        self.assertIsNotNone(state)
        self.assertEqual(state["stars"], 3)
        self.assertEqual(
            state["nodes"],
            [{"index": index, "active": True} for index in range(1, 6)],
        )

    def test_sp_huaji_layout_is_detected_from_two_level_labels(self):
        self.assertTrue(_is_sp_huaji_layout("王巫遮天1级王巫遮天2级生命447>982"))
        self.assertFalse(_is_sp_huaji_layout("攻击力+22生命值+118"))

    def test_sp_huaji_layout_falls_back_to_left_star_group(self):
        from custom.action.agent_info_collector import HUAJI_SP_STAR_CENTERS_LEFT

        image = np.zeros((1280, 720, 3), dtype=np.uint8)
        self.assertFalse(_is_sp_huaji_layout("", image))
        x, y = HUAJI_SP_STAR_CENTERS_LEFT[0]
        image[y - 5:y + 6, x - 5:x + 6] = (0, 200, 255)
        self.assertTrue(_is_sp_huaji_layout("", image))


if __name__ == "__main__":
    unittest.main()
