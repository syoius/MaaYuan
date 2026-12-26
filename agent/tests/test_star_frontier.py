"""Synthetic viewport tests for landing corrections and contiguous inventory."""
import copy
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'agent'))

from star_fixture_inputs import replay_owner, synthetic_page
from utils.star_four_row_inventory import (
    PositionInventory,
    assess_frontier,
    initial_forward_plan,
    plan_forward,
)


def observed_page(base, first, row_count=4):
    page, image = synthetic_page(base, first, lengths=(4,) * row_count)
    geometry = page['geometry']
    geometry['rowCenters'] = [first + 167 * row for row in range(row_count)]
    for record in list(page['records']):
        card = record['card']
        boxes = [card[key] for key in ('discRect', 'levelRect', 'nameRect')]
        if any(box['y'] < 272 for box in boxes):
            card.update(completeness='partial_top', evidence=['disc_or_ocr_roi_above_content_top'])
        elif any(box['y'] + box['height'] > 1044 for box in boxes):
            card.update(completeness='partial_bottom', evidence=['disc_or_ocr_roi_below_content_bottom'])
        if card['completeness'] != 'complete':
            page['records'].remove(record)
    return page, image


class FrontierTests(unittest.TestCase):
    def assessment(self, previous, current, *, previous_base=0, next_row=4):
        old_page, before = previous
        new_page, after = current
        plan = initial_forward_plan(observed_page(0, 403)[0]['geometry'])
        return assess_frontier(old_page, new_page, before, after, plan,
                               previous_base=previous_base, next_row=next_row)

    def test_three_new_rows_with_one_overlap_advance_the_frontier(self):
        before = observed_page(0, 403)
        after = observed_page(3, 335)
        inventory = PositionInventory('main')
        inventory.accept_initial(before[0])
        decision = self.assessment(before, after)
        self.assertEqual(decision['physical_base'], 3)
        self.assertEqual(decision['frontier_center_px'], 502)
        self.assertEqual(decision['correction_px'], 0)
        result = inventory.accept_frontier(decision['page'])
        self.assertEqual(result['new_count'], 12)
        self.assertEqual(inventory.next_row, 7)
        self.assertEqual(set(inventory.positions),
                         {(row, col) for row in range(7) for col in range(4)})
        plan = plan_forward(inventory.last_page['geometry'],
                            frontier_offset=inventory.next_row - inventory.last_base)
        self.assertEqual(plan['target_rows'], 4)

    def test_undershoot_moves_forward_when_too_few_new_rows_fit(self):
        decision = self.assessment(observed_page(0, 403), observed_page(3, 480))
        self.assertEqual(decision['physical_base'], 3)
        self.assertEqual(decision['frontier_center_px'], 647)
        self.assertIsNone(decision['page'])
        self.assertGreater(decision['correction_px'], 0)

    def test_visible_name_anchor_survives_the_unread_frontier_clipped_at_top(self):
        before = observed_page(0, 282, row_count=5)
        after = observed_page(4, 325)
        # The previous geometry includes clipped row 0; its first OCR row is physical row 1.
        decision = self.assessment(before, after, previous_base=1)
        self.assertEqual(decision['physical_base'], 4)
        self.assertEqual(decision['frontier_center_px'], 325)
        self.assertIsNone(decision['page'])
        self.assertLess(decision['correction_px'], 0)

    def test_unknown_interior_name_cannot_be_committed(self):
        before = observed_page(0, 403)
        after = observed_page(3, 335)
        page, _ = after
        record = next(record for record in page['records'] if (record['row'], record['column']) == (1, 1))
        record['resolved']['name'] = None
        reference = copy.deepcopy(page)
        decision = self.assessment(before, after)
        self.assertTrue(decision is None or decision['page'] is None)
        self.assertEqual(page, reference)


    def test_clipped_already_accepted_top_does_not_trigger_reverse_correction(self):
        decision = self.assessment(observed_page(0, 403), observed_page(3, 325))
        self.assertEqual(decision['physical_base'], 3)
        self.assertEqual(decision['frontier_center_px'], 492)
        self.assertEqual(decision['correction_px'], 0)
        self.assertEqual(len(decision['page']['records']), 12)

    def test_longer_safe_forward_swipe_stays_in_the_content_viewport(self):
        page, _ = observed_page(0, 442)
        plan = plan_forward(page['geometry'], frontier_offset=4)
        self.assertEqual(plan['target_rows'], 4)
        self.assertGreater(plan['touch_length_px'], 700)
        self.assertLessEqual(plan['touch_length_px'], 740)
        begin, end = plan['swipe_begin'], plan['swipe_end']
        self.assertEqual(begin[1] - end[1], plan['touch_length_px'])
        self.assertLessEqual(280, end[1])
        self.assertLessEqual(begin[1], 1040)


    def test_scan_reassesses_a_short_landing_before_committing_new_rows(self):
        from custom.action.star_full_local_ocr_shadow import FullShadowSession

        initial = observed_page(0, 403)
        short = observed_page(3, 480)
        corrected = observed_page(3, 335)
        owner, saved, gestures, _ = replay_owner([initial, short, corrected], [corrected[1]], ROOT)
        inventory = owner.inventories['main']
        inventory.accept_initial(initial[0])
        plan = initial_forward_plan(initial[0]['geometry'])
        summary = {'normal_pages': 1, 'swipes': 1}

        result = FullShadowSession.process_frontier(owner, summary, inventory, initial[1], short[1],
                                                    short[0], plan, time.perf_counter(), {})

        self.assertIs(result[0], corrected[1])
        self.assertEqual([page['status'] for page in saved],
                         ['frontier_correction_required', 'position_merged'])
        correction, _ = gestures[0]
        self.assertGreater(correction['swipe_begin'][1], correction['swipe_end'][1])
        self.assertEqual(summary['frontier_corrections'], 1)
        self.assertEqual(inventory.next_row, 7)
        self.assertEqual(len(inventory.positions), 28)


if __name__ == '__main__':
    unittest.main()
