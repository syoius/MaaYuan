"""Regression coverage for the filter render and filtered inventory boundaries."""
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from custom.action.star_full_local_ocr_shadow import FullShadowSession, StarScanLocal
from star_fixture_inputs import synthetic_page
from utils.star_backpack_filter import filter_selection, initial_list_fits_in_view
from utils.star_four_row_inventory import PositionInventory


class FilterTests(TestCase):
    def test_loading_panel_is_distinct_from_a_ready_unfiltered_panel(self):
        image = np.full((1280, 720, 3), 20, np.uint8)
        image[409:836, 31:689] = 228
        self.assertIsNone(filter_selection(image))
        image[734:762, 425:454] = (106, 74, 77)
        self.assertIsNone(filter_selection(image))
        for x, y, color in ((117, 562, (255, 255, 255)), (322, 562, (69, 255, 127)),
                            (527, 562, (255, 185, 49)), (117, 638, (255, 78, 164)),
                            (322, 638, (64, 151, 255))):
            image[y-5:y+5, x-5:x+5] = color
        self.assertEqual(filter_selection(image), frozenset())
        image[625:651, 345:366] = (148, 196, 235)
        self.assertEqual(filter_selection(image), frozenset({'orange'}))
        image[625:651, 141:157] = (148, 196, 235)
        self.assertEqual(filter_selection(image), frozenset({'purple', 'orange'}))

    def test_short_top_confirms_empty_or_one_card_and_rejects_unaccounted_content(self):
        page, _ = synthetic_page(first=357, lengths=(1,))
        image = np.full((1280, 720, 3), 55, np.uint8)
        self.assertTrue(initial_list_fits_in_view(image, {**page['geometry'], 'cards': []}))
        image[330:384, 91:147] = 215
        self.assertTrue(initial_list_fits_in_view(image, page['geometry']))
        with self.assertRaisesRegex(RuntimeError, 'unaccounted'):
            initial_list_fits_in_view(image, {**page['geometry'], 'cards': []})
        shifted, _ = synthetic_page(first=325, lengths=(1,))
        with self.assertRaisesRegex(RuntimeError, 'first row'):
            initial_list_fits_in_view(image, shifted['geometry'])

    def test_filtered_tail_uses_only_viable_slots_and_leaves_ambiguous_offsets_unmerged(self):
        owner = SimpleNamespace(scan_scope='orange', sections={}, bag={'complete': True, 'currentCount': 30})
        inventory = PositionInventory('main')
        inventory.accept_initial(synthetic_page()[0])
        tail = synthetic_page(4, 433, (4, 4, 4, 2))[0]
        summary = {}
        self.assertIsNone(FullShadowSession._select_terminal_offset(owner, summary, inventory, tail, [3, 4]))
        self.assertIsNone(inventory.pending_terminal)
        self.assertEqual(len(inventory.items), 16)
        self.assertEqual(summary['terminal_selection']['basis'], 'filtered_slot_coverage')
        self.assertEqual(FullShadowSession._select_terminal_offset(owner, summary, inventory, tail, [4]), 4)

    def test_ambiguous_filtered_tail_passes_through_verified_recovery(self):
        image = object()
        inventory = Mock()
        owner = SimpleNamespace(scan_scope='orange', inventories={'main': inventory}, section='main',
                                swipe_capture=Mock(return_value=(image, {})), recognize=Mock(),
                                recover_position=Mock(return_value=('new', 'page', 'plan')))
        stop = {'state': 'NO_MOVE_CANDIDATE'}
        page = {'sourceImageId': 'tail'}
        plan = {'touch_length_px': 120}
        stats = {'bottom_attempts': 0, 'bottom_resumes': 0, 'terminal_selection': {'candidates': [3, 4]}}
        choices = {'row_offsets': [3, 4]}
        with (patch.object(FullShadowSession, '_observe_terminal_probe', return_value=(stop, page)),
              patch('custom.action.star_full_local_ocr_shadow.classify_boundary', return_value=stop),
              patch.object(FullShadowSession, '_select_terminal_offset', return_value=None)):
            result = FullShadowSession._confirm_terminal_candidates(owner, stats, image, image, plan, page, choices)
        self.assertEqual(result, ('new', 'page', 'plan'))
        owner.recover_position.assert_called_once_with(stats, inventory, page, image, image, plan, reanchor=True)
        inventory.merge_terminal.assert_not_called()

    def test_orange_only_reads_experience_then_sets_filter_on_main_once(self):
        session = self.custom_session('orange')
        FullShadowSession.scan_custom(session, 'main-top')
        self.assert_custom_route(session, [
            call.read_experience(),
            call.switch('main', stabilize_list=False), call.apply_orange_filter('main'),
            call.scan('main', 'main-filtered'), call.switch('support'), call.scan('support', 'support-tab'),
        ])

    def test_purple_main_reads_unfiltered_main_and_experience_before_filtering_support(self):
        session = self.custom_session('orange_with_purple_main')
        FullShadowSession.scan_custom(session, 'main-top')
        self.assert_custom_route(session, [
            call.scan('main', 'main-top'), call.read_experience(),
            call.switch('support', stabilize_list=False), call.apply_orange_filter('support'),
            call.scan('support', 'support-filtered'),
        ])

    def test_purple_main_output_keeps_requested_qualities_and_real_slots(self):
        main_items = [{'quality': quality, 'physicalRow': 0, 'sourceColumn': column}
                      for column, quality in enumerate(('橙', '紫', '蓝', '橙'))]
        support_items = [{'quality': '橙', 'physicalRow': 0, 'sourceColumn': 0}]
        owner = SimpleNamespace(scan_scope='orange_with_purple_main',
                                inventories={'main': SimpleNamespace(items=main_items),
                                             'support': SimpleNamespace(items=support_items)},
                                sections={'main': {'complete': True}, 'support': {'complete': True}})
        result = FullShadowSession.inventory_sections(owner)
        self.assertEqual(result['main'], {'complete': True, 'count': 3,
                                         'items': [main_items[0], main_items[1], main_items[3]]})
        self.assertEqual(result['support'], {'complete': True, 'count': 1, 'items': support_items})
        self.assertEqual(len(main_items), 4)

    def assert_custom_route(self, session, route):
        phases = {'read_experience', 'scan', 'switch', 'apply_orange_filter', 'quality_filter.restore'}
        self.assertEqual([step for step in session.mock_calls if step[0] in phases], route)

    @staticmethod
    def custom_session(scope):
        session = Mock(scan_scope=scope, experience={'complete': True})
        session.defer_capture_writes.side_effect = nullcontext
        session.apply_orange_filter.side_effect = lambda section: f'{section}-filtered'
        session.stabilize.side_effect = lambda image, *_args: image
        session.read_bag.side_effect = lambda image: image
        session.switch.side_effect = lambda section, **_settings: f'{section}-tab'
        return session

    def test_reusable_action_routes_scopes_to_separate_local_output(self):
        context = object()
        action = StarScanLocal()
        for scope, parameter in (('full', ''), ('orange', '{"scope":"orange"}'),
                                 ('orange_with_purple_main', '{"scope":"orange_with_purple_main"}')):
            with self.subTest(scope=scope), patch('custom.action.star_full_local_ocr_shadow.FullShadowSession') as session:
                session.return_value.execute.return_value = True
                self.assertTrue(action.run(context, SimpleNamespace(custom_action_param=parameter)))
                session.assert_called_once_with(context, {'shadow': True, 'output': f'debug/star-local-scan/{scope}'},
                                                scan_scope=scope)
