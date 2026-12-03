import copy
import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_ROOT))

from custom.action.operator_growth_exchange import (  # noqa: E402
    build_v3_document,
    commit_v3_document,
    discover_v3_schema,
    preview_v3_document,
    _redact,
    validate_v3_document,
    write_v3_document,
)


class OperatorGrowthExchangeTests(unittest.TestCase):
    def sample_record(self, **changes):
        record = {
            "operator_id": "char_095_zhangyan",
            "name": "张燕",
            "name_raw": "张燕",
            "stats": {"level": 100, "cultivation": 17, "attack": 8000, "life": 30000},
            "oddities": {
                "攻击力": {"current": 500, "max": 500},
                "生命值": {"current": 2600, "max": 2600},
                "治疗加成": {"current": 15, "max": 15},
            },
            "huaji": {
                "layout": "regular",
                "stars": 3,
                "nodes": [
                    {"index": 1, "active": True},
                    {"index": 2, "active": True},
                    {"index": 3, "active": False},
                    {"index": 4, "active": False},
                    {"index": 5, "active": False},
                ],
                "awakened": False,
            },
            "disc_configs": [
                {
                    "available": True,
                    "slots": [
                        {"state": "active", "name": "攻击力大幅提升"},
                        {"state": "active", "name": "噢"},
                        {"state": "active", "name": "初始能量+1"},
                    ],
                },
                {
                    "available": True,
                    "slots": [
                        {"state": "active", "name": "攻击力大幅提升"},
                        {"state": "active", "name": "噢"},
                        {"state": "active", "name": "初始能量+1"},
                    ],
                },
            ],
            "collection_debug": {"operator_match": "name", "operator_candidates": []},
        }
        record.update(changes)
        return record

    def test_uncertain_basic_number_keeps_confirmed_field_in_exchange_format(self):
        for stats, expected in (({"level": None, "cultivation": 17}, {"elite": 17}),
                                ({"level": 100, "cultivation": None}, {"level": 100}),
                                ({"level": None, "cultivation": None}, {})):
            with self.subTest(stats=stats):
                document = build_v3_document([self.sample_record(stats=stats)], "uncertain-number")
                entry = document["records"][0]["entries"][0]
                self.assertEqual({key: entry[key] for key in ("level", "elite") if key in entry}, expected)
                self.assertNotIn("cultivation", entry)
                self.assertEqual(entry["section_status"]["basic"], "partial" if expected else "unavailable")
                validate_v3_document(document, discover_v3_schema())

    def test_disc_ocr_aliases_match_catalog(self):
        from custom.action.operator_growth_exchange import _canonical_disc_name
        for operator_id, raw, expected in (
            ("char_055_xiahoudun", "进人战斗获得能量", "进入战斗获得能量"),
            ("char_082_huanggai", "生命低时攻击提升", "生命低时提升攻击"),
        ):
            with self.subTest(operator_id=operator_id):
                self.assertEqual(_canonical_disc_name(operator_id, raw), expected)

    def test_disc_attack_word_order_matches_both_directions_and_keeps_catalog_name(self):
        from custom.action import operator_growth_exchange as exchange

        for state in ("高", "低"):
            first, second = f"生命{state}时攻击提升", f"生命{state}时提升攻击"
            for formal, raw in ((first, second), (second, first)):
                with self.subTest(formal=formal, raw=raw), mock.patch.object(
                    exchange, "_operator_catalog_by_id",
                    return_value={"char_test": {"discs": [{"ot_name": formal}]}},
                ):
                    self.assertEqual(exchange._canonical_disc_name("char_test", raw), formal)
            self.assertEqual(exchange._normalise_disc_name(f"前缀{first}"), f"前缀{first}")
            self.assertEqual(exchange._normalise_disc_name(f"{first}后缀"), f"{first}后缀")

    def test_blue_max_layout_requires_catalog_and_exports_stage_19(self):
        from custom.action.operator_growth_exchange import _operator_catalog_by_id, _star_level, set_operator_catalog

        self.addCleanup(_operator_catalog_by_id.cache_clear)
        set_operator_catalog({"OPERATORS": [
            {"id": "blue-test", "rarity": 3}, {"id": "gold-test", "rarity": 5},
        ]})
        huaji = {"layout": "max", "stars": 4, "nodes": [], "awakened": False}
        record = self.sample_record(operator_id="blue-test", huaji=huaji)
        document = build_v3_document([record], "blue-max")
        validate_v3_document(document)
        entry = document["records"][0]["entries"][0]
        self.assertEqual(entry["star_level"], 19)
        self.assertEqual(entry["section_status"]["huaji"], "ready")
        for operator_id, value in (
            ("gold-test", huaji), ("unknown-test", huaji),
            ("blue-test", {**huaji, "stars": 3}),
            ("blue-test", {**huaji, "awakened": True}),
        ):
            with self.subTest(operator_id=operator_id, huaji=value):
                self.assertEqual(_star_level({"operator_id": operator_id, "huaji": value}), ("review", None))

    def test_blue_regular_huaji_rejects_overflow_without_clamping(self):
        from custom.action import operator_growth_exchange as exchange

        with mock.patch.object(exchange, "_operator_catalog_by_id", return_value={"blue-test": {"rarity": 3}}):
            for stars, active_nodes, expected in (
                (1, 0, ("ready", 1)),
                (3, 1, ("ready", 14)),
                (3, 4, ("ready", 17)),
                (3, 5, ("ready", 18)),
                (4, 0, ("ready", 19)),
                (4, 1, ("review", None)),
                (4, 4, ("review", None)),
                (4, 5, ("review", None)),
            ):
                with self.subTest(stars=stars, active_nodes=active_nodes):
                    huaji = {
                        "layout": "regular", "stars": stars, "awakened": False,
                        "nodes": [{"index": i, "active": i <= active_nodes} for i in range(1, 6)],
                    }
                    record = self.sample_record(operator_id="blue-test", huaji=huaji)
                    self.assertEqual(exchange._star_level(record), expected)
                    entry = build_v3_document([record], "blue-huaji-guard")["records"][0]["entries"][0]
                    self.assertEqual(entry["section_status"]["huaji"], expected[0])
                    self.assertEqual(entry["section_status"]["basic"], "ready")
                    if expected[1] is None:
                        self.assertNotIn("star_level", entry)
                    else:
                        self.assertEqual(entry["star_level"], expected[1])

    def test_blue_awakening_is_review_while_max_gold_and_sp_are_preserved(self):
        from custom.action import operator_growth_exchange as exchange

        catalog = {"blue-test": {"rarity": 3}, "gold-test": {"rarity": 5}, "blue-testsp": {"rarity": 3}}
        cases = (
            ("blue-test", {"layout": "awakened", "stars": 5, "awakened": False}, ("review", None)),
            ("blue-test", {"layout": "regular", "stars": 3, "awakened": True}, ("review", None)),
            ("blue-test", {"layout": "pending_awaken", "stars": 5, "awakened": False}, ("review", None)),
            ("blue-test", {"layout": "max", "stars": 4, "awakened": False}, ("ready", 19)),
            ("gold-test", {"layout": "awakened", "stars": 5, "awakened": True}, ("ready", 31)),
            ("gold-test", {"layout": "pending_awaken", "stars": 5, "awakened": False}, ("ready", 30)),
            ("blue-testsp", {"layout": "sp", "stars": 4, "awakened": False}, ("ready", 4)),
            ("blue-testsp", {"layout": "sp", "stars": 5, "awakened": False}, ("ready", 5)),
            ("blue-testsp", {"layout": "awakened", "stars": 5, "awakened": True}, ("review", None)),
        )
        with mock.patch.object(exchange, "_operator_catalog_by_id", return_value=catalog):
            for operator_id, huaji, expected in cases:
                with self.subTest(operator_id=operator_id, huaji=huaji):
                    self.assertEqual(exchange._star_level({"operator_id": operator_id, "huaji": huaji}), expected)

    def test_document_shape_and_one_source_account(self):
        document = build_v3_document([self.sample_record()], "stable-1", "代号鸢")
        validate_v3_document(document)
        self.assertEqual(document["format"], "myshare-operator-exchange")
        self.assertEqual(document["version"], 3)
        self.assertEqual(len(document["accounts"]), 1)
        self.assertEqual(document["records"][0]["record_id"], "scan:stable-1")
        self.assertEqual(document["records"][0]["game"], "代号鸢")
        self.assertNotIn("game", document["records"][0]["entries"][0])
        self.assertIn("observed_at", document["records"][0]["entries"][0])

    def test_current_agent_report_can_be_converted(self):
        report_path = Path(__file__).resolve().parents[2] / "AgentInfoReport.json"
        report = (
            json.loads(report_path.read_text(encoding="utf-8"))
            if report_path.exists()
            else {"records": [self.sample_record()], "updated_at": "2026-01-01T00:00:00+08:00"}
        )
        document = build_v3_document(
            report.get("records", []),
            "sample-report",
            "代号鸢",
            exported_at=report.get("updated_at"),
            effective_at=report.get("updated_at"),
        )
        validate_v3_document(document)
        self.assertEqual(document["records"][0]["record_type"], "operator_snapshot")

    def test_same_scan_id_is_stable_and_new_scan_id_changes(self):
        first = build_v3_document([self.sample_record()], "stable-1", "代号鸢", exported_at="2026-01-01T00:00:00+08:00", effective_at="2026-01-01T00:00:00+08:00")
        second = build_v3_document([self.sample_record()], "stable-1", "代号鸢", exported_at="2026-01-01T00:00:00+08:00", effective_at="2026-01-01T00:00:00+08:00")
        third = build_v3_document([self.sample_record()], "stable-2", "代号鸢", exported_at="2026-01-01T00:00:00+08:00", effective_at="2026-01-01T00:00:00+08:00")
        self.assertEqual(first, second)
        self.assertNotEqual(first["records"][0]["record_id"], third["records"][0]["record_id"])

    def test_multiple_single_operator_records_form_valid_import_document(self):
        first = build_v3_document([self.sample_record()], "checkpoint-1", "代号鸢")
        second_record = self.sample_record(
            operator_id="char_084_chendengsp",
            name="陈登·黍王",
            name_raw="陈登黍王",
            disc_configs=None,
        )
        second = build_v3_document([second_record], "checkpoint-2", "代号鸢")
        combined = copy.deepcopy(second)
        combined["records"] = [first["records"][0], second["records"][0]]

        validate_v3_document(combined, discover_v3_schema())

        self.assertEqual(
            [record["record_id"] for record in combined["records"]],
            ["scan:checkpoint-1", "scan:checkpoint-2"],
        )

    def test_unmatched_identity_is_not_emitted_as_entry(self):
        document = build_v3_document([self.sample_record(operator_id=None)], "stable-1")
        self.assertEqual(document["records"][0]["entries"], [])
        self.assertEqual(len(document["records"][0]["unmatched"]), 1)

    def test_star_level_mappings_and_node_review(self):
        pending = self.sample_record(huaji={"layout": "pending_awaken", "stars": 5, "nodes": [], "awakened": False})
        awakened = self.sample_record(huaji={"layout": "awakened", "stars": 5, "nodes": [], "awakened": True})
        broken = self.sample_record(huaji={"layout": "regular", "stars": 2, "nodes": [{"index": 1, "active": False}]})
        for record, expected in ((pending, 30), (awakened, 31)):
            entry = build_v3_document([record], "x")["records"][0]["entries"][0]
            self.assertEqual(entry["star_level"], expected)
        entry = build_v3_document([broken], "x")["records"][0]["entries"][0]
        self.assertNotIn("star_level", entry)
        self.assertEqual(entry["section_status"]["huaji"], "review")

    def test_sp_star_level_is_direct(self):
        record = self.sample_record(huaji={"layout": "sp", "stars": 4, "nodes": [], "awakened": False})
        entry = build_v3_document([record], "x")["records"][0]["entries"][0]
        self.assertEqual(entry["star_level"], 4)

    @mock.patch("custom.action.operator_growth_exchange._operator_rarity", return_value=4)
    def test_four_star_oddity_uses_350_limit_and_stable_keys(self, rarity):
        record = self.sample_record(
            huaji={
                "layout": "regular",
                "stars": 4,
                "nodes": [{"index": i, "active": i <= 2} for i in range(1, 6)],
                "awakened": False,
            },
            oddities={
                "field_1": {"current": 350},
                "field_2": {"current": 1820},
                "field_3": {"current": 11},
            },
        )
        entry = build_v3_document([record], "x")["records"][0]["entries"][0]
        self.assertEqual(
            entry["combat_stats"]["oddities"],
            {
                "attack": {"current": 350},
                "hp": {"current": 1820},
                "special": {"current": 11},
            },
        )
        self.assertEqual(entry["section_status"]["oddities"], "ready")

        record["oddities"]["field_1"]["current"] = 351
        entry = build_v3_document([record], "x")["records"][0]["entries"][0]
        self.assertEqual(entry["section_status"]["oddities"], "review")
        self.assertEqual(entry["diagnostics"]["oddity_warnings"], ["attack=351 exceeds 4-star limit 350"])
        rarity.assert_called_with(record["operator_id"])

    def test_inactive_discs_are_not_exported_and_equipment_is_absent(self):
        record = self.sample_record()
        record["disc_configs"][0]["slots"].append({"state": "inactive", "name": "专属四"})
        document = build_v3_document([record], "x")
        entry = document["records"][0]["entries"][0]
        self.assertEqual(
            entry["disc_loadouts"][0]["discs"],
            [{"ot_name": "攻击力大幅提升"}, {"ot_name": "噢"}, {"ot_name": "初始能量+1"}],
        )
        self.assertNotIn("equipment", entry["section_status"])
        self.assertNotIn("equipped_star_stones", entry)
        self.assertNotIn("star_stones_by_loadout", entry["diagnostics"])

    def test_single_disc_config_is_ready_but_failed_second_config_is_partial(self):
        for single_config, expected in ((True, "ready"), (False, "partial")):
            with self.subTest(single_config=single_config):
                record = self.sample_record()
                record["disc_configs"][1] = {
                    "index": 2, "available": False, "slots": [],
                    **({"single_config": True, "reason": "单套命盘"} if single_config else
                       {"reason": "切换后命盘内容未发生变化"}),
                }
                entry = build_v3_document([record], "single-disc")["records"][0]["entries"][0]
                self.assertEqual(entry["section_status"]["disc_loadouts"], expected)
                self.assertEqual(len(entry["disc_loadouts"]), 1)

    def test_collector_marks_confirmed_single_config_in_comparison_too(self):
        from custom.action import agent_info_collector as collector

        first = {"available": True, "label": "命盘一", "slots": [], "signature": ()}
        expected = {"index": 2, "available": False, "single_config": True, "reason": "单套命盘", "slots": []}
        for comparison in (None, {"captures": [{"enhanced_config": dict(first)}]}):
            with self.subTest(comparison=comparison is not None):
                reader = collector._AgentInfoReader.__new__(collector._AgentInfoReader)
                reader.roi = collector.ROI_CONFIGS["代号鸢"]
                reader._require_page = mock.Mock()
                reader.click = mock.Mock()
                reader._click_until_page = mock.Mock()
                reader._operator_by_id = mock.Mock(return_value=None)
                reader._scan_disc_config = mock.Mock(return_value=first)
                reader._toggle_disc = mock.Mock(return_value=False)
                configs = reader._collect_discs({}, comparison=comparison)
                self.assertEqual(configs[1], expected)
                reader._scan_disc_config.assert_called_once()
                if comparison is not None:
                    self.assertEqual(comparison["enhanced_configs"][1], expected)

    def test_locked_disc_is_exported_with_active_discs(self):
        record = self.sample_record()
        record["disc_configs"] = [
            {
                "available": True,
                "label": "命盘一",
                "slots": [
                    {"state": "locked", "name": "防御时恢复生命"},
                    {"state": "active", "name": "噢"},
                    {"state": "active", "name": "啥？"},
                ],
            },
            {"available": False, "slots": []},
        ]

        entry = build_v3_document([record], "partial-discs")["records"][0]["entries"][0]

        self.assertEqual(
            entry["disc_loadouts"],
            [
                {
                    "id": "disc_1",
                    "name": "命盘一",
                    "discs": [
                        {"ot_name": "防御时恢复生命"},
                        {"ot_name": "噢"},
                        {"ot_name": "啥？"},
                    ],
                }
            ],
        )
        self.assertEqual(entry["section_status"]["disc_loadouts"], "partial")

    def test_disc_names_normalise_ui_punctuation_and_variant_character(self):
        cases = (
            (
                "char_095_zhangyan",
                ["攻击力大幅提升", "噢", "初始能量+1"],
                ["噢", "啥?", "初始能量+1"],
                ["噢", "啥？", "初始能量+1"],
            ),
            (
                "char_084_chendengsp",
                ["雨顺物康", "初始能量+3", "普攻伤害小幅增加"],
                ["初始能量+1", "时和岁丰", "积善余庆"],
                ["初始能量+1", "时和岁丰", "积善馀庆"],
            ),
        )
        for operator_id, first_names, raw_names, expected_names in cases:
            with self.subTest(operator_id=operator_id):
                record = self.sample_record(operator_id=operator_id)
                record["disc_configs"] = [
                    {
                        "available": True,
                        "label": "命盘一",
                        "slots": [
                            {"state": "active", "name": name}
                            for name in first_names
                        ],
                    },
                    {
                        "available": True,
                        "label": "命盘二",
                        "slots": [
                            {"state": "active", "name": name}
                            for name in raw_names
                        ],
                    },
                ]

                entry = build_v3_document([record], "disc-normalisation")["records"][0]["entries"][0]

                self.assertEqual(
                    [item["ot_name"] for item in entry["disc_loadouts"][1]["discs"]],
                    expected_names,
                )
                self.assertEqual(entry["section_status"]["disc_loadouts"], "ready")

    def test_one_unmatched_disc_name_does_not_drop_the_whole_loadout(self):
        record = self.sample_record(operator_id="char_095_zhangyan")
        record["disc_configs"] = [
            {
                "available": True,
                "label": "命盘一",
                "slots": [
                    {"state": "active", "name": "噢"},
                    {"state": "active", "name": "无法确认"},
                    {"state": "active", "name": "初始能量+1"},
                ],
            },
            {"available": False, "slots": []},
        ]

        entry = build_v3_document([record], "partial-disc")["records"][0]["entries"][0]

        self.assertEqual(
            entry["disc_loadouts"][0]["discs"],
            [{"ot_name": "噢"}, {"ot_name": "初始能量+1"}],
        )
        self.assertEqual(entry["section_status"]["disc_loadouts"], "partial")
        self.assertEqual(entry["diagnostics"]["disc_name_review"], ["无法确认"])

    def test_disc_cell_name_and_unique_missing_character_export_ready(self):
        from custom.action import operator_growth_exchange as exchange

        exchange._operator_catalog_by_id.cache_clear()
        self.addCleanup(exchange._operator_catalog_by_id.cache_clear)
        for cell_name in ("音义既远", "音义远"):
            with self.subTest(cell_name=cell_name):
                record = self.sample_record(operator_id="char_071_caozhi", disc_configs=[{
                    "available": True, "slots": [
                        {"state": "active", "name": "音义远", "cell_name": cell_name},
                    ],
                }] * 2)
                entry = build_v3_document([record], "disc-cell-name")["records"][0]["entries"][0]
                self.assertEqual(entry["section_status"]["disc_loadouts"], "ready")
                self.assertNotIn("disc_name_review", entry["diagnostics"])
                for loadout in entry["disc_loadouts"]:
                    self.assertEqual(loadout["discs"], [{"ot_name": "音义既远"}])

    def test_disc_missing_character_is_conservative_and_checks_aliases(self):
        from custom.action import operator_growth_exchange as exchange

        catalog = {"char_test": {"discs": [{
            "ot_name": "音义既远", "aliases": ["青衿致远"], "abbreviation": "君不我见",
        }]}}
        with mock.patch.object(exchange, "_operator_catalog_by_id", return_value=catalog):
            for raw in ("音义远", " 音 义远 ", "青衿远", "君不见"):
                with self.subTest(raw=raw):
                    self.assertEqual(exchange._canonical_disc_name_missing_one("char_test", raw), "音义既远")
            for raw in ("", "音义", "音义既远", "音义近远", "音义既远处"):
                with self.subTest(raw=raw):
                    self.assertIsNone(exchange._canonical_disc_name_missing_one("char_test", raw))
            self.assertIsNone(exchange._canonical_disc_name_missing_one("char_unknown", "音义远"))

    def test_disc_exact_cell_name_precedes_missing_character_and_ambiguity_reviews_both(self):
        from custom.action import operator_growth_exchange as exchange

        catalog = {"char_test": {"discs": [{"ot_name": "音义既远"}, {"ot_name": "君不我见"}]}}
        record = self.sample_record(operator_id="char_test", disc_configs=[{
            "available": True, "single_config": True, "slots": [
                {"state": "active", "name": "音义远", "cell_name": "君不我见"},
            ],
        }])
        with mock.patch.object(exchange, "_operator_catalog_by_id", return_value=catalog):
            entry = build_v3_document([record], "disc-exact-first")["records"][0]["entries"][0]
            self.assertEqual(entry["disc_loadouts"][0]["discs"], [{"ot_name": "君不我见"}])
            catalog["char_test"]["discs"].append({"ot_name": "音义长远"})
            self.assertIsNone(exchange._canonical_disc_name_missing_one("char_test", "音义远"))
            record["disc_configs"][0]["slots"] = [
                {"state": "active", "name": "音义远", "cell_name": "无法确认"},
                {"state": "active", "name": "音义远", "cell_name": "音义远"},
            ]
            entry = build_v3_document([record], "disc-ambiguous")["records"][0]["entries"][0]
            self.assertEqual(entry["section_status"]["disc_loadouts"], "review")
            self.assertNotIn("disc_loadouts", entry)
            self.assertEqual(entry["diagnostics"]["disc_name_review"], ["音义远", "无法确认"])

    def test_unknown_catalog_operator_never_passes_raw_disc_names(self):
        record = self.sample_record(operator_id="char_not_in_catalog")

        entry = build_v3_document([record], "missing-catalog")["records"][0]["entries"][0]

        self.assertNotIn("disc_loadouts", entry)
        self.assertEqual(entry["section_status"]["disc_loadouts"], "review")
        self.assertEqual(
            entry["diagnostics"]["disc_catalog_review"]["operator_id"],
            "char_not_in_catalog",
        )

    def test_final_catalog_guard_rejects_non_catalog_canonical_name(self):
        record = self.sample_record()
        with mock.patch(
            "custom.action.operator_growth_exchange._canonical_disc_name",
            return_value="不存在的命盘",
        ):
            entry = build_v3_document([record], "final-disc-guard")["records"][0]["entries"][0]

        self.assertNotIn("disc_loadouts", entry)
        self.assertEqual(entry["section_status"]["disc_loadouts"], "review")

    def test_similar_catalog_name_is_not_forced_by_fuzzy_matching(self):
        record = self.sample_record()
        record["disc_configs"] = [
            {
                "available": True,
                "label": "命盘一",
                "slots": [
                    {"state": "active", "name": "初始能量+2"},
                    {"state": "active", "name": "噢"},
                ],
            },
            {"available": False, "slots": []},
        ]

        entry = build_v3_document([record], "no-fuzzy-disc")["records"][0]["entries"][0]

        self.assertEqual(
            entry["disc_loadouts"][0]["discs"],
            [{"ot_name": "噢"}],
        )
        self.assertEqual(entry["section_status"]["disc_loadouts"], "partial")
        self.assertEqual(entry["diagnostics"]["disc_name_review"], ["初始能量+2"])

    def test_single_letter_ocr_suffix_resolves_to_catalog_name(self):
        record = self.sample_record(operator_id="char_109_chenqun")
        record["disc_configs"] = [
            {
                "available": True,
                "label": "命盘一",
                "slots": [
                    {"state": "active", "name": "行药C"},
                    {"state": "active", "name": "伐谋"},
                ],
            },
            {"available": False, "slots": []},
        ]

        entry = build_v3_document([record], "disc-letter-suffix")["records"][0]["entries"][0]

        self.assertEqual(
            entry["disc_loadouts"][0]["discs"],
            [{"ot_name": "行药"}, {"ot_name": "伐谋"}],
        )
        self.assertEqual(entry["section_status"]["disc_loadouts"], "partial")
        self.assertNotIn("disc_name_review", entry["diagnostics"])

    def test_disc_ocr_suffix_rules_match_in_collection_and_exchange(self):
        from custom.action import agent_info_collector as collector
        from custom.action import operator_growth_exchange as exchange

        cases = (
            ("谋无遗策0", "谋无遗策", True),
            ("谋无遗策00", "谋无遗策", True),
            ("常棣0O", "常棣", True),
            ("行药C", "行药", True),
            ("初始能量+3", "初始能量+3", True),
            ("初始能量+30", "初始能量+3", False),
            ("初始能量+300", "初始能量+3", False),
            ("谋无遗策000", "谋无遗策", False),
            ("谋无遗策0o", "谋无遗策", False),
            ("谋无遗策O0", "谋无遗策", False),
            ("谋无遗策12", "谋无遗策", False),
            ("谋无遗策0O化", "谋无遗策", False),
        )
        for module in (exchange, collector):
            for raw, catalog, expected in cases:
                with self.subTest(implementation=module.__name__, raw=raw, catalog=catalog):
                    self.assertEqual(module._disc_ocr_name_matches(raw, catalog), expected)

        by_id = {"char_x": {"id": "char_x", "discs": [{"ot_name": "谋无遗策"}]}}
        with mock.patch.object(exchange, "_operator_catalog_by_id", return_value=by_id):
            self.assertEqual(exchange._canonical_disc_name("char_x", "谋无遗策00"), "谋无遗策")

    def test_locked_disc_without_name_uses_unlock_description(self):
        record = self.sample_record(operator_id="char_114_chenji")
        record["disc_configs"] = [
            {
                "available": True,
                "label": "命盘一",
                "slots": [
                    {
                        "state": "locked",
                        "name": None,
                        "unlock_description": "【书刀】获得额外效果:攻击力提升60%。回合结束时攻击力降低20%(3回合)",
                    },
                    {"state": "active", "name": "至德"},
                ],
            },
            {"available": False, "slots": []},
        ]

        entry = build_v3_document([record], "locked-description")["records"][0]["entries"][0]

        self.assertEqual(
            entry["disc_loadouts"][0]["discs"],
            [{"ot_name": "言不务华"}, {"ot_name": "至德"}],
        )

    def test_locked_disc_description_alias_exports_only_canonical_name(self):
        from custom.action import operator_growth_exchange as exchange

        operator = {"id": "char_095_zhangyan", "discs": [{
            "ot_name": "标准命盘", "desp": "原始描述", "desp_aliases": ["攻击提升60%"],
        }]}
        record = self.sample_record(disc_configs=[{
            "available": True, "slots": [{
                "state": "locked", "name": None, "unlock_description": "攻击提升60％",
            }],
        }])
        with mock.patch.object(exchange, "_operator_catalog_by_id", return_value={operator["id"]: operator}):
            entry = build_v3_document([record], "locked-description-alias")["records"][0]["entries"][0]

        self.assertEqual(entry["disc_loadouts"][0]["discs"], [{"ot_name": "标准命盘"}])
        self.assertNotIn("disc_name_review", entry["diagnostics"])

    def test_disc_description_matching_rules_in_collection_and_exchange(self):
        from custom.action import agent_info_collector as collector
        from custom.action import operator_growth_exchange as exchange

        reader = collector._AgentInfoReader.__new__(collector._AgentInfoReader)
        cases = [
            ("alias", "别名描述", [
                {"ot_name": "甲", "desp": "原始描述", "desp_aliases": [None, 3, "", " ", "别名描述"]},
            ], "甲"),
            ("exact_alias_before_containment", "攻击提升60%", [
                {"ot_name": "甲", "desp": "攻击提升"},
                {"ot_name": "乙", "desp_aliases": ["攻击提升60％"]},
            ], "乙"),
            ("exact_description_before_alias_containment", "攻击提升60%", [
                {"ot_name": "甲", "desp_aliases": ["攻击提升"]},
                {"ot_name": "乙", "desp": "攻击提升60%"},
            ], "乙"),
            ("alias_contains_input", "攻击提升", [
                {"ot_name": "甲", "desp_aliases": ["攻击提升60%"]},
            ], "甲"),
            ("input_contains_alias", "攻击提升60%", [
                {"ot_name": "甲", "desp_aliases": ["攻击提升"]},
            ], "甲"),
            ("ambiguous_exact", "攻击提升60%", [
                {"ot_name": "甲", "desp": "攻击提升60%"},
                {"ot_name": "乙", "desp_aliases": ["攻击提升60％"]},
            ], None),
            ("ambiguous_containment", "攻击提升", [
                {"ot_name": "甲", "desp": "攻击提升60%"},
                {"ot_name": "乙", "desp_aliases": ["攻击提升80%"]},
            ], None),
            ("duplicate_candidates_same_name", "攻击提升", [
                {"ot_name": "甲", "desp": "攻击提升", "desp_aliases": ["攻击提升", "攻击提升60%"]},
            ], "甲"),
            ("empty_candidates", "攻击提升", [
                {"ot_name": "甲", "desp_aliases": [None, 3, "", " ", "!!!"]},
            ], None),
            ("empty_normalised_input", "!!!", [
                {"ot_name": "甲", "desp_aliases": ["攻击提升"]},
            ], None),
        ]
        cases.extend(
            (f"non_list_aliases_{index}", "攻击提升", [
                {"ot_name": "甲", "desp": "原始描述", "desp_aliases": invalid},
            ], None)
            for index, invalid in enumerate(("攻击提升", {"攻击提升": True}, 3, None))
        )
        for label, description, discs, expected in cases:
            with self.subTest(case=label):
                operator = {"id": "test", "discs": discs}
                with mock.patch.object(collector.logger, "bind") as bind:
                    self.assertEqual(reader._lookup_disc(operator, description), expected)
                    if label.startswith("ambiguous_"):
                        bind.assert_called_once_with(console=False)
                        bind.return_value.warning.assert_called_once()
                        self.assertIn("命盘描述匹配不唯一", bind.return_value.warning.call_args.args[0])
                    else:
                        bind.return_value.warning.assert_not_called()
                with mock.patch.object(exchange, "_operator_catalog_by_id", return_value={"test": operator}):
                    self.assertEqual(exchange._canonical_disc_description("test", description), expected)

    def test_disc_description_alias_preserves_meaningful_trailing_number(self):
        record = self.sample_record(operator_id="char_084_chendengsp")
        record["disc_configs"] = [
            {
                "available": True,
                "label": "命盘一",
                "slots": [
                    {"state": "active", "name": "雨顺物康"},
                    {"state": "active", "name": "初始能量+3"},
                    {"state": "active", "name": "普攻伤害小幅增加"},
                ],
            },
            {"available": False, "slots": []},
        ]

        entry = build_v3_document([record], "numeric-disc-name")["records"][0]["entries"][0]

        self.assertEqual(
            entry["disc_loadouts"][0]["discs"],
            [
                {"ot_name": "雨顺物康"},
                {"ot_name": "初始能量+3"},
                {"ot_name": "普攻伤害小幅增加"},
            ],
        )

    def test_unavailable_sections_do_not_emit_empty_values(self):
        record = self.sample_record(disc_configs=None, oddities={})
        entry = build_v3_document([record], "x")["records"][0]["entries"][0]
        self.assertNotIn("disc_loadouts", entry)
        self.assertNotIn("equipped_star_stones", entry)
        self.assertNotIn("oddities", entry["combat_stats"])
        self.assertEqual(entry["section_status"]["disc_loadouts"], "unavailable")

    def test_real_catalog_exports_sp_initial_energy_without_typo(self):
        from custom.action import operator_growth_exchange as exchange

        catalog = json.loads((AGENT_ROOT / "operators.json").read_text(encoding="utf-8"))
        by_id = {item["id"]: item for item in catalog["OPERATORS"]}
        with mock.patch.object(exchange, "_operator_catalog_by_id", return_value=by_id):
            self.assertEqual(
                exchange._canonical_disc_name("char_084_chendengsp", "初始能量+3"),
                "初始能量+3",
            )

    def test_xunyou_catalog_aliases_export_canonical_name_in_both_loadouts(self):
        from custom.action import operator_growth_exchange as exchange

        exchange._operator_catalog_by_id.cache_clear()
        self.addCleanup(exchange._operator_catalog_by_id.cache_clear)
        record = self.sample_record(operator_id="char_074_xunyou", disc_configs=[
            {"available": True, "slots": [{"state": "active", "name": raw}]}
            for raw in ("初是能量+3", "初是+3")
        ])
        document = build_v3_document([record], "xunyou-aliases")
        validate_v3_document(document, discover_v3_schema())
        entry = document["records"][0]["entries"][0]
        self.assertEqual(entry["section_status"]["disc_loadouts"], "ready")
        for loadout in entry["disc_loadouts"]:
            self.assertEqual(loadout["discs"], [{"ot_name": "初始能量+3"}])

    def test_disc_aliases_export_only_canonical_names_and_reject_ambiguity(self):
        from custom.action import operator_growth_exchange as exchange

        self.addCleanup(exchange._operator_catalog_by_id.cache_clear)
        exchange.set_operator_catalog({"OPERATORS": [{
            "id": "char_074_xunyou", "name": "荀攸", "discs": [
                {"ot_name": "初始能量+3", "aliases": ["新错读甲", "新错读乙", "冲突读法", None, 3, ""]},
                {"ot_name": "于无声处", "aliases": ["冲突读法"]},
                {"ot_name": "惊雷低声", "aliases": "不应逐字匹配"},
            ],
        }]})
        for raw in ("新错读甲", "新错读乙"):
            with self.subTest(raw=raw):
                record = self.sample_record(operator_id="char_074_xunyou", disc_configs=[{
                    "available": True, "slots": [{"state": "active", "name": raw}],
                }])
                entry = build_v3_document([record], "aliases")["records"][0]["entries"][0]
                self.assertEqual(entry["disc_loadouts"][0]["discs"], [{"ot_name": "初始能量+3"}])
        for raw in ("冲突读法", "不应逐字匹配", "不", "3", "未配置错字"):
            with self.subTest(raw=raw):
                self.assertIsNone(exchange._canonical_disc_name("char_074_xunyou", raw))
        self.assertEqual(exchange._canonical_disc_name("char_074_xunyou", "惊雷低声"), "惊雷低声")

    def test_http_200_business_rejection_is_reported_and_redacted(self):
        from custom.action import operator_growth_exchange as exchange

        document = build_v3_document([self.sample_record()], "rejected")
        for request in (preview_v3_document, commit_v3_document):
            with self.subTest(request=request.__name__):
                response = mock.MagicMock()
                response.status = 200
                response.read.return_value = json.dumps({"data": {
                    "rejected": 1,
                    "items": [{"status": "rejected", "blocking_errors": [{
                        "code": "invalid_disc_loadout",
                        "message": "disc is not in the operator catalog secret-token",
                    }]}],
                }}).encode()
                response.__enter__.return_value = response
                with mock.patch.object(exchange.urllib_request, "urlopen", return_value=response):
                    with self.assertRaisesRegex(RuntimeError, "invalid_disc_loadout") as error:
                        request(document, "https://example.test", "secret-token")
                self.assertNotIn("secret-token", str(error.exception))

    def test_write_does_not_contain_token(self):
        document = build_v3_document([self.sample_record()], "x")
        with tempfile.TemporaryDirectory() as directory:
            path = write_v3_document(document, Path(directory) / "exchange.json")
            self.assertNotIn("secret-token", path.read_text(encoding="utf-8"))

    def test_error_redaction_does_not_expose_token(self):
        self.assertNotIn("secret-token", _redact("server echoed secret-token", "secret-token"))

    def test_preview_and_commit_send_identical_frozen_document(self):
        document = build_v3_document([self.sample_record()], "same-body")
        bodies = []

        class Response:
            status = 200

            def read(self):
                return b'{"data":{"accepted":1}}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def open_request(request, timeout):
            bodies.append(request.data)
            return Response()

        with mock.patch("custom.action.operator_growth_exchange.urllib_request.urlopen", side_effect=open_request):
            preview_v3_document(document, "http://example.test", "secret-token")
            commit_v3_document(document, "http://example.test", "secret-token")

        self.assertEqual(bodies[0], bodies[1])
        self.assertNotIn("secret-token", bodies[0].decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
