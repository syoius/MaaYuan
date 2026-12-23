"""无设备回归检查。模拟点击，不连接游戏。"""
import importlib.util
import itertools
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "agent/custom/action/chonglou.py"
spec = importlib.util.spec_from_file_location("chonglou", path)
cl = importlib.util.module_from_spec(spec)
# 导入 AgentServer 会切换 Maa 的动态库，单元测试只模拟注册。
server = SimpleNamespace(custom_action=lambda _: lambda cls: cls)
with patch.object(sys, "path", [str(ROOT / "agent"), *sys.path]):
    importlib.import_module("utils")
    with patch.dict(sys.modules, {"maa.agent.agent_server": SimpleNamespace(AgentServer=server)}):
        spec.loader.exec_module(cl)

A, B, C, D = cl.TAGS
Card, Word = cl.Card, cl.Word


class ChonglouTests(unittest.TestCase):
    def test_choice(self):
        cards = cl.choices([Word(A, 128, 754), Word("習風祈雨".translate(cl.TRANSLATE), 360, 734),
                            Word(D, 361, 770), Word(B, 590, 754)])
        self.assertEqual(cl.choose(cards, (C, A, B)).tags, (C, D))
        self.assertEqual(cl.choose([cards[0], cards[2]], (B, A)).tags, (B,))
        self.assertEqual(cl.tags([Word("参伐", 0, 0), Word("临斩", 0, 0)]), (A,))

    def test_blank_and_duplicate(self):
        order = cl.priority(dict(slot1="留空", slot2=B, slot3=B, slot4=D))
        self.assertEqual(order, (B, D, A, C))
        self.assertEqual(cl.choose([Card((A,), 0, 0)], order).tags, (A,))
        self.assertEqual(cl.priority({f"slot{i}": "留空" for i in range(1, 5)}), cl.TAGS)
        self.assertIsNone(cl.choose([], order))

    def test_all_permutations(self):
        for colors in itertools.permutations("金紫蓝"):
            for tags in itertools.permutations(cl.TAGS):
                cards = [Card((tags[3],), 1, 2, colors[0]),
                         Card(tags[:2], 3, 4, colors[1]),
                         Card(tags[:2], 5, 6, colors[2])]
                self.assertIs(cl.choose(cards, tags, colors), cards[1])
                candidates = [Card((t,), i, 0, colors[0]) for i, t in enumerate(cl.TAGS)]
                self.assertEqual(cl.choose(candidates, tags, colors).tags, tags[:1])

    def test_double_ties(self):
        cards = [Card((A,), 1, 2, "紫"), Card((C,D), 3, 4, "紫"),
                 Card((B,D), 5, 6, "紫")]
        self.assertIs(cl.choose(cards, cl.TAGS, "紫蓝金"), cards[0])
        self.assertIs(cl.choose(cards, (C, A), "紫蓝金"), cards[1])
        single = Card((B,), 8, 2, "金")
        self.assertIs(cl.choose([single, cards[2]], cl.TAGS, "金紫蓝"), cards[2])

    def test_custom_names_then_dual_color_and_tags(self):
        context = SimpleNamespace(tasker=SimpleNamespace(controller=None),
                                  get_node_data=lambda _: {"attach": {
                                      "custom_priority_enabled": True,
                                      "preferred_names": "雩祀　恩澤 打錯了",
                                  }})
        session = cl.Session(context)
        self.assertEqual(session.names, ("雩祀", "恩泽", "打错了"))
        cards = [
            Card((A,), 0, 0, "金", title="甲"),
            Card((B,), 0, 0, "金", title="乙"),
            Card((A,), 0, 0, "蓝", title="丁"),
            Card((A, D), 0, 0, "紫", title="丙"),
            Card((), 0, 0, "金", title="恩泽"),
            Card((D,), 0, 0, "蓝", title="雩祀"),
        ]
        self.assertEqual([c.title for c in cl.ranked(cards, cl.TAGS, "金紫蓝", session.names)],
                         ["雩祀", "恩泽", "丙", "甲", "丁", "乙"])
        choices = cl.choices([Word(A, 120, 752), Word(B, 360, 752)],
                             [Word("恩泽", 590, 510)], session.names)
        self.assertEqual(cl.choose(choices, cl.TAGS, names=session.names).x, 590)

    def test_shop_geometry_and_sold(self):
        im = np.zeros((1280,720,3), dtype=np.uint8)
        im[562:589,77:201] = (50, 110, 185)
        words = [Word("甲乙",139,575), Word(C,138,625), Word(A,140,662), Word("600",155,744)]
        self.assertEqual(cl.shop_cards(im,words,0), [Card((C,A),139,575,"金",0,False,"甲乙")])
        self.assertFalse(cl.shop_cards(im,words+[Word("售罄",138,540)],0))
        self.assertFalse(cl.shop_cards(im,words,1))
        self.assertEqual(cl.shop_cards(im,words[:-1],0), cl.shop_cards(im,words,0))

    def test_status_before_color_only_skips_marked_card(self):
        words = [Word("甲乙", 139, 575), Word(A, 139, 625), Word("600", 155, 744),
                 Word("丙丁", 361, 575), Word(B, 361, 625), Word("600", 377, 744)]
        for status in ("售罄", "已拥有", "已擁有"):
            with self.subTest(status=status), patch.object(cl, "color_at", return_value="金") as color:
                cards = cl.shop_cards(None, words + [Word(status, 139, 530)], 0)
                self.assertEqual([c.title for c in cards], ["丙丁"])
                color.assert_called_once_with(None, 361, 575)
        for text in ("售", "拥有", "已购", "售空"):
            self.assertFalse(cl.unavailable(text))

    def test_missing_shop_title_retries_card_roi(self):
        words = [Word(C, 361, 689), Word("300", 375, 803)]
        read_title = Mock(return_value=[Word("兰时", 361, 633)])
        with patch.object(cl, "color_at", return_value="蓝"):
            cards = cl.shop_cards(None, words, 1, read_title=read_title)
        self.assertEqual(cards, [Card((C,), 361, 633, "蓝", 1, False, "兰时")])
        read_title.assert_called_once_with((292, 610, 138, 75))

    def fake_shop(self, colors="紫金蓝", free=False, count=6):
        s = cl.Session.__new__(cl.Session)
        s.colors, s.order = colors, cl.TAGS
        s.names = None
        stock = [("甲","金"),("乙","紫"),("丙","紫"),("丁","蓝"),("戊","蓝"),("己","蓝")][:count]
        s.move = Mock(side_effect=lambda page: page)
        s.read_shop = Mock(return_value=None)
        def row(frame, page):
            return [Card((A,), cl.SHOP_COLUMN_CENTERS[x] if free else x, 575, color, page, free, title)
                    for x,(title,color) in enumerate(stock[page*3:page*3+3])]
        s.row = row
        def buy(card):
            stock.remove((card.title,card.color))
            return "bought", cl.SHOP
        s.purchase = Mock(side_effect=buy)
        return s

    def test_plan_survives_reordering(self):
        s = self.fake_shop()
        self.assertTrue(s.shop())
        self.assertEqual([(c.args[0].title, c.args[0].x) for c in s.purchase.call_args_list],
                         [("乙",1),("丙",1),("甲",0),("丁",0),("戊",0),("己",0)])
        self.assertEqual([c.args[0] for c in s.move.call_args_list], [1,0])
        s.read_shop.assert_called_once()

    def test_insufficient(self):
        for colors, expected in [("紫金蓝","乙丁戊己"),("金紫蓝","甲乙丙丁戊己"),("蓝金紫","丁")]:
            s = self.fake_shop(colors)
            s.purchase.side_effect = lambda c: ("short" if c.color == colors[0] else "bought", cl.SHOP)
            self.assertTrue(s.shop())
            self.assertEqual("".join(c.args[0].title for c in s.purchase.call_args_list), expected)

    def test_empty_and_partially_stocked_shop(self):
        for count in range(6):
            with self.subTest(count=count):
                s = self.fake_shop(count=count)
                self.assertTrue(s.shop())
                self.assertEqual(s.purchase.call_count, count)

    def test_free_sweep(self):
        s = self.fake_shop(free=True)
        s.names = ("乙",)
        s.ocr = Mock(side_effect=[
            [Word("甲乙",139,544), Word("乙丙",361,544)],
            [Word("乙丙",139,544)],
            [Word("售罄",139,510), Word("甲乙",139,544), Word("还在",361,544)],
        ])
        s.purchase = Mock(return_value=("bought", None))
        with patch.object(cl,"color_at",return_value=""):
            self.assertTrue(s.shop())
        self.assertEqual([c.args[0].title for c in s.purchase.call_args_list], ["甲乙", "乙丙"])
        self.assertEqual([c.args[0].x for c in s.purchase.call_args_list], [139, 139])
        s.move.assert_not_called()
        words = [Word("甲乙",139,544), Word("20",155,712)]
        with patch.object(cl,"color_at",return_value=""):
            self.assertTrue(cl.shop_cards(None,words,0)[0].free)

    def test_shop_paid_price_overrides_zero_read(self):
        s = cl.Session.__new__(cl.Session)
        card = Card((A,), 139, 575)
        zero = Word("0", 150, 744)
        paid = Word("1500", 150, 744)
        s.ocr = Mock(return_value=[zero])
        self.assertFalse(s.is_free_shop(None, [paid], card))
        s.ocr.assert_not_called()
        s.ocr.side_effect = [[zero], [paid]]
        self.assertFalse(s.is_free_shop(None, [zero], card))
        s.ocr.side_effect = [[Word("20", 150, 744)], [zero]]
        self.assertTrue(s.is_free_shop(None, [], card))

    def test_shortage_retry(self):
        for count, expected in [(2,"short"),(4,"exit")]:
            s = cl.Session.__new__(cl.Session)
            s.screen = Mock(side_effect=["重楼事件-铜斧刃不足"]*count+[cl.SHOP])
            s.match = lambda name, im: name == im
            s.click, s.act = Mock(), Mock()
            self.assertEqual(s.purchase(Card((A,),139,575)), (expected, cl.SHOP if count == 2 else None))
            self.assertEqual(s.act.call_count,min(count,3))

    def test_free_sweep_stops_after_agent_handles_shortage(self):
        s = self.fake_shop(free=True)
        s.ocr = Mock(return_value=[Word("甲乙", 139, 544)])
        s.purchase = Mock(return_value=("short", None))
        with patch.object(cl, "color_at", return_value="蓝"):
            self.assertTrue(s.shop())
        self.assertEqual(s.purchase.call_count, 1)
        self.assertEqual(s.purchase.call_args.kwargs, {"free_sweep": True})
        s.move.assert_not_called()

    def test_free_sweep_cancels_paid_confirmation(self):
        for price, outcome in [("1500", "paid"), ("1,500", "paid"), ("600", "paid"), ("300", "paid"),
                               ("1560", "uncertain_price"), ("2600", "uncertain_price"),
                               ("2,600", "uncertain_price")]:
            with self.subTest(price=price):
                s = cl.Session.__new__(cl.Session)
                s.screen = Mock(side_effect=[cl.CONFIRM_PURCHASE, cl.SHOP])
                s.match = lambda name, im: name == im
                s.click, s.cancel = Mock(), Mock()
                s.ocr = Mock(side_effect=[
                    [Word("确定", 488, 742)],
                    [Word(f"以{price}个铜斧刃购买横渡", 200, 550)],
                ])
                self.assertEqual(s.purchase(Card((A,), 139, 575, title="横渡"), free_sweep=True),
                                 (outcome, cl.SHOP))
                s.cancel.assert_called_once_with(cl.CONFIRM_PURCHASE)
                s.click.assert_called_once()

    def test_free_sweep_resumes_normal_shop_only_for_known_amount(self):
        for amount, keeps_shopping in [("600", True), ("2600", False)]:
            with self.subTest(amount=amount):
                s = self.fake_shop(count=1)
                initial = object()
                s.read_shop = Mock(return_value=initial)
                normal_row = s.row
                s.row = Mock(side_effect=[
                    [Card((A,), 139, 575, free=True, title="乙丙")],
                    normal_row(initial, 0),
                    normal_row(1, 1),
                    normal_row(0, 0),
                    [],
                ])
                s.ocr = Mock(return_value=[Word("乙丙", 139, 575), Word(amount, 150, 744)])
                with patch.object(cl, "color_at", return_value="金"):
                    self.assertTrue(s.shop())
                self.assertEqual(s.purchase.call_count, int(keeps_shopping))
                self.assertEqual(s.move.call_count, 2 if keeps_shopping else 0)

    def test_popup_optional(self):
        for extra in [[],["重楼-获得购买奖励","重楼事件-激活著录强化"]]:
            s = cl.Session.__new__(cl.Session)
            s.screen = Mock(side_effect=["重楼-确认购买-2",*extra,cl.SHOP])
            s.match = lambda name, im: name == im
            s.click, s.act = Mock(), Mock()
            s.ocr = lambda im,roi:[Word("以1500个铜斧刃购买横渡",200,550), Word("确定", 489, 744)]
            self.assertEqual(s.purchase(Card((A,),139,575,"金",0,False,"横渡")), ("bought", cl.SHOP))
            self.assertEqual(s.act.call_count,len(extra))
            self.assertEqual(s.click.call_count,2)

    def test_purchase_retries_visible_buttons(self):
        s = cl.Session.__new__(cl.Session)
        s.screen = Mock(side_effect=["重楼-确认购买金"] * 2
                        + ["重楼-确认购买-2"] * 2 + [cl.SHOP])
        s.match = lambda name, im: name == im
        s.click = Mock()
        s.ocr = Mock(side_effect=[
            [Word("购买", 361, 972)], [Word("横渡", 350, 550)],
            [Word("购买", 361, 972)], [Word("横渡", 350, 550)],
            [Word("确定", 489, 744)], [Word("横渡", 350, 550)],
            [Word("确定", 489, 744)], [Word("横渡", 350, 550)],
        ])
        self.assertEqual(s.purchase(Card((A,), 139, 575, "金", 0, False, "横渡")), ("bought", cl.SHOP))
        self.assertEqual([call.args for call in s.click.call_args_list],
                         [(49, 550), (361, 972), (361, 972), (489, 744), (489, 744)])
        self.assertEqual([call.args[1] for call in s.ocr.call_args_list],
                         [cl.PURCHASE_BUTTON_ROI, cl.DETAILS_ROI] * 2
                         + [cl.CONFIRM_BUTTON_ROI, cl.CONFIRM_MESSAGE_ROI] * 2)

    def test_detail_unavailable_is_not_purchased(self):
        for status in ("售罄", "已拥有", "已擁有"):
            with self.subTest(status=status):
                s = cl.Session.__new__(cl.Session)
                s.screen = Mock(side_effect=[cl.PURCHASE, cl.SHOP])
                s.match = lambda name, im: name == im
                s.click = Mock()
                s.dismiss = Mock(side_effect=[True, False])
                s.ocr = Mock(side_effect=[
                    [Word("购买", 361, 972)], [Word("横渡", 350, 550), Word(status, 350, 700)],
                ])
                self.assertEqual(s.purchase(Card((A,), 139, 575, title="横渡")), ("unavailable", cl.SHOP))
                s.click.assert_called_once()

    def test_regular_confirmation_rejects_different_name(self):
        s = cl.Session.__new__(cl.Session)
        s.screen = Mock(side_effect=[cl.CONFIRM_PURCHASE, cl.SHOP])
        s.match = lambda name, im: name == im
        s.click, s.cancel = Mock(), Mock()
        s.ocr = Mock(side_effect=[[Word("确定", 489, 744)], [Word("初阳", 350, 550)]])
        self.assertEqual(s.purchase(Card((A,), 139, 575, title="横渡")), ("cancelled", cl.SHOP))
        s.cancel.assert_called_once_with(cl.CONFIRM_PURCHASE)
        s.click.assert_called_once()

    def test_unopened_shop_card_retries_outer_frame(self):
        s = cl.Session.__new__(cl.Session)
        s.screen = Mock(side_effect=[cl.SHOP] * 3)
        s.match = lambda name, im: name == im
        s.click = Mock()
        s.ocr = Mock(return_value=[])
        card = Card((A,), 139, 575, "金", title="横渡")
        with patch.object(cl, "shop_cards", return_value=[card]):
            self.assertEqual(s.purchase(card), ("skip", cl.SHOP))
        self.assertEqual([call.args for call in s.click.call_args_list], [(49, 550)] * 3)

    def test_tag_popup_closes_and_retries_outer_frame(self):
        s = cl.Session.__new__(cl.Session)
        tag = "词条说明"
        s.screen = Mock(side_effect=[tag, cl.SHOP, cl.CONFIRM_PURCHASE, cl.SHOP])
        s.match = lambda name, im: name == im
        s.click = Mock()
        card = Card((A,), 139, 575, "金", title="横渡")
        def ocr(image, roi, minimum=0.75):
            if image == tag:
                return [Word("包含此标签的著录强化", 216, 548)]
            if roi == cl.CONFIRM_BUTTON_ROI:
                return [Word("确定", 488, 742)]
            if roi == cl.CONFIRM_MESSAGE_ROI:
                return [Word("以0个铜斧刃购买横渡", 200, 550)]
            return []
        s.ocr = ocr
        with patch.object(cl, "shop_cards", return_value=[card]):
            self.assertEqual(s.purchase(card, free_sweep=True), ("bought", cl.SHOP))
        self.assertEqual([call.args for call in s.click.call_args_list],
                         [(49, 550), cl.SHOP_TAG_DISMISS_POINT, (49, 550), (488, 742)])

    def test_free_confirmation_accepts_zero_alias(self):
        self.assertEqual(cl.confirmation_amounts("以20個銅斧刃購買"), {"20"})
        self.assertIsNone(cl.free_price_transition({"20"}))

    def test_incomplete_confirmation_button_is_not_clicked(self):
        s = cl.Session.__new__(cl.Session)
        s.screen = Mock(return_value=cl.CONFIRM_PURCHASE)
        s.match = lambda name,im: name == im
        s.click = Mock()
        s.ocr = Mock(return_value=[Word("定", 488, 742)])
        with patch.object(cl.time, "sleep"):
            self.assertEqual(s.purchase(Card((A,), 139, 575, title="饮虹")), ("exit", None))
        s.click.assert_called_once_with(49, 550, post_delay=1.5)

    def test_priority_slots_only_when_checking(self):
        opts = json.loads((ROOT / "assets/interface.json").read_bytes())["option"]
        agent = opts["重楼-著录与购物模式"]["cases"][1]
        self.assertEqual(agent["option"], ["重楼Agent-是否检查著录", "重楼Agent-酎金市自动购物",
                                          "重楼Agent-是否自定义优先著录"])
        off, on = opts["重楼Agent-是否检查著录"]["cases"]
        self.assertFalse(off.get("option"))
        self.assertEqual(on["option"], [f"著录优先级{i}" for i in range(1, 5)])
        for case, target in [(off, "著录-确认选择"), (on, "重楼Agent-选著录")]:
            self.assertEqual(case["pipeline_override"]["重楼事件-选择著录"]["next"][0], target)
        nodes = json.loads((ROOT / "assets/resource/base/pipeline/sp/chonglou/agent.json").read_bytes())
        for color in opts["重楼Agent-购物顺序"]["cases"]:
            config = nodes[cl.CONFIG]["attach"].copy()
            config.update(color["pipeline_override"][cl.CONFIG]["attach"])
            self.assertEqual(cl.priority(config), cl.TAGS)
            self.assertEqual(config["colors"], color["name"].replace("→", ""))

    def test_kill_farming_routes(self):
        opts = json.loads((ROOT / "assets/interface.json").read_bytes())["option"]
        cases = opts["重楼-路径优先级"]["cases"]
        farming = next(c for c in cases if c["name"] == "刷击杀")["pipeline_override"]
        mining = next(c for c in cases if c["name"] == "挖煤")["pipeline_override"]
        entries = ("重楼事件-下一步", "重楼事件-中途进入")
        self.assertEqual({k: v for k, v in farming.items() if k not in entries}, mining)
        priority = [
            "战斗", "精英战斗", "占验", "奖励", "迷雾", "酎金市", "生祭灯",
            "助祭台", "传音壁", "传音壁2", "照影壁", "天通幻境",
        ]
        tiles = ["重楼事件-" + name for name in priority]
        for lang in ("base", "zh_tw"):
            path = ROOT / "assets/resource" / lang / "pipeline/sp/chonglou/chonglou.json"
            nodes = json.loads(path.read_bytes())
            for name in entries:
                with self.subTest(lang=lang, node=name):
                    route = farming[name]["next"]
                    original = nodes[name]["next"]
                    # 两个入口可用的路线不同，保留各自的弹窗和异常处理顺序。
                    self.assertEqual(
                        [n for n in route if n not in tiles],
                        [n for n in original if n not in tiles],
                    )
                    self.assertEqual(
                        [n for n in route if n in tiles],
                        [n for n in tiles if n in original],
                    )

    def test_skip_final_reuses_restart(self):
        opts = json.loads((ROOT / "assets/interface.json").read_bytes())["option"]
        cases = opts["重楼-最终挑战行为"]["cases"]
        skip = next(c for c in cases if c["name"] == "退出并继续循环")["pipeline_override"]
        self.assertEqual(list(skip), ["重楼事件-最终挑战"])
        final = skip["重楼事件-最终挑战"]
        self.assertEqual(final["action"]["type"], "DoNothing")
        self.assertEqual(final["next"][0], "重楼事件-左上角重开")
        self.assertNotIn("重楼事件-开始战斗", final["next"])

    def test_settings(self):
        opts = json.loads((ROOT/"assets/interface.json").read_bytes())["option"]
        mode = opts["重楼-著录与购物模式"]
        self.assertEqual(mode["default_case"], "无 Agent 版")
        self.assertEqual(mode["cases"][0]["pipeline_override"], {})
        self.assertEqual(len(opts["重楼Agent-购物顺序"]["cases"]), 6)
        self.assertFalse(opts["重楼Agent-酎金市自动购物"]["cases"][0]["pipeline_override"][cl.SHOP]["enabled"])
        for i in range(1,5):
            slot = opts[f"著录优先级{i}"]
            self.assertEqual(tuple(case["name"] for case in slot["cases"]), cl.TAGS)
            self.assertEqual(slot["default_case"], cl.TAGS[i - 1])
        files = [ROOT/"assets/resource"/lang/"pipeline/sp/chonglou/agent.json"
                 for lang in ("base","zh_tw")]
        self.assertEqual(files[0].read_bytes(),files[1].read_bytes())


if __name__ == "__main__":
    unittest.main()
