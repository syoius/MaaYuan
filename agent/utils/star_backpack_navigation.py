"""Unified supported entry: home / observatory / any star-backpack section.

Entering the backpack from the observatory resets to main/top by game rule.
No reverse swipe or top-image correlation is needed or performed here.
"""
from __future__ import annotations
import time

import cv2
import numpy as np

from utils.star_frame_stability import LIST_HEIGHT, LIST_WIDTH, LIST_X, LIST_Y
from utils.star_geometry import create_screenshot_profile, refine_star_content_bounds
from utils.star_grid_geometry import build_card_candidates, find_circle_proposals


TAB_READY_TIMEOUT_S = 4.0
TAB_POLL_INTERVAL_S = .15
TAB_RENDER_GRACE_S = 1.5

def _hit(context,node,image):
    detail=context.run_recognition(node,image)
    return bool(detail and detail.hit)

def identify_star_entry(context,image):
    if _hit(context,'星石本地OCR-已在背包',image):return 'backpack'
    if _hit(context,'已在界面-观星',image):return 'observatory'
    if _hit(context,'已在界面-左半屏',image) or _hit(context,'已在界面-右半屏',image):return 'home'
    return 'unknown'

def run_navigation_node(context,node,*,post_delay=1000):
    if context.tasker.stopping:raise InterruptedError('navigation stopped')
    override={node:{'next':[],'on_error':[],'pre_delay':0,'post_delay':post_delay,'timeout':6000}}
    detail=context.run_task(node,override)
    if not detail or not detail.status.succeeded:raise RuntimeError('navigation failed: '+node)
    return detail

def prepare_star_backpack_entry(context,capture,record):
    start=time.perf_counter();image=capture('entry-start');kind=identify_star_entry(context,image)
    result={'start':kind,'nodes':[],'success':False}
    try:
        if kind=='backpack':
            run_navigation_node(context,'返回上级界面');result['nodes'].append('返回上级界面')
            run_navigation_node(context,'已在界面-观星',post_delay=0);result['nodes'].append('已在界面-观星')
            image=capture('entry-observatory')
            if not _hit(context,'已在界面-观星',image):raise RuntimeError('backpack back did not reach observatory')
        elif kind!='observatory':
            # Reuse the guide's route from home or a screen it can leave safely.
            detail=context.run_task('进入界面-观星',{'进入界面-观星':{'timeout':20000}})
            if not detail or not detail.status.succeeded:raise RuntimeError('could not navigate to the observatory')
            result['nodes'].append('进入界面-观星');image=capture('entry-observatory')
            if not _hit(context,'已在界面-观星',image):raise RuntimeError('observatory not confirmed')
        run_navigation_node(context,'星石本地OCR-点击背包入口');result['nodes'].append('星石本地OCR-点击背包入口')
        # A successful click can precede the rendered page transition. Wait without another gesture.
        run_navigation_node(context,'星石本地OCR-已在背包',post_delay=0);result['nodes'].append('星石本地OCR-已在背包')
        image=capture('entry-main-backpack')
        if not _hit(context,'星石本地OCR-已在背包',image):raise RuntimeError('backpack identity missing after navigation')
        # Selected main Tab identity only; no top-reset experiment or reverse gesture.
        if float(image[225:245,90:102,2].mean())<150:raise RuntimeError('main Tab not selected after re-entry')
        result.update(success=True,main_top_by_game_rule=True,reverse_swipes=0)
        return image,result
    except BaseException as exc:
        result['error']=str(exc)
        raise
    finally:
        result['navigation_ms']=(time.perf_counter()-start)*1000;record(result)


def _previous_list_visible(image, previous_gray):
    viewport = image[LIST_Y:LIST_Y + LIST_HEIGHT, LIST_X:LIST_X + LIST_WIDTH]
    current = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
    if np.array_equal(previous_gray, current):
        return True
    # Ignore uniform fades and allow for a small shift of the old list.
    margin = 2
    template = previous_gray[margin:-margin, margin:-margin]
    if not np.ptp(template) or not np.ptp(current):
        return False
    scores = cv2.matchTemplate(current, template, cv2.TM_CCOEFF_NORMED)
    return float(scores.max()) >= .99


def _support_has_visible_items(image):
    base = create_screenshot_profile(image)
    circles = find_circle_proposals(image, base)
    profile = refine_star_content_bounds(base, layout_hint='maayuan_mumu')
    cards = build_card_candidates(circles, profile)
    first = next((card for card in cards if card['completeness'] == 'complete'), None)
    return first is not None and first['columnIndex'] == 0


def wait_for_backpack_tab(capture, check_identity, section, previous_gray):
    """Wait for the selected tab and its rendered contents after one click."""
    start = time.monotonic()
    # Experience icons can be visible before the tab animation finishes and
    # their colors are reliable. Keep the established render delay for this tab.
    if section == 'experience':
        time.sleep(TAB_RENDER_GRACE_S)
    label = f'selected-{section}'
    attempt = 0
    reason = 'no confirmed frame'
    while time.monotonic() - start < TAB_READY_TIMEOUT_S:
        image = capture(label if attempt == 0 else f'{label}-ready-{attempt}')
        try:
            check_identity(image, section)
        except RuntimeError as error:
            reason = str(error)
        else:
            if previous_gray is not None and _previous_list_visible(image, previous_gray):
                reason = 'the previous tab list is still visible'
            # An empty view can be a loading frame. Keep the old grace period
            # when there is no positive item evidence or no previous frame.
            elif (time.monotonic() - start >= TAB_RENDER_GRACE_S
                  or (section == 'support' and previous_gray is not None and _support_has_visible_items(image))):
                return image
            else:
                reason = 'the selected tab contents have not rendered'
        attempt += 1
        time.sleep(TAB_POLL_INTERVAL_S)
    raise RuntimeError(f'{section} tab did not become ready: {reason}')
