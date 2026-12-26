"""Navigate and verify the quality controls on the 720×1280 star backpack."""
from __future__ import annotations

import time

from utils.star_backpack_navigation import TAB_POLL_INTERVAL_S, TAB_READY_TIMEOUT_S, run_navigation_node
from utils.star_four_row_inventory import layout


# The color dots stay the same. Sample the chip backgrounds beside them.
CHIPS = {
    'white': (149, 562), 'green': (354, 562), 'blue': (559, 562),
    'purple': (149, 638), 'orange': (354, 638),
}
SWATCHES = {
    (117, 562): (255, 255, 255), (322, 562): (69, 255, 127), (527, 562): (255, 185, 49),
    (117, 638): (255, 78, 164), (322, 638): (64, 151, 255),
}
ORANGE_SELECTION = frozenset({'orange'})


def filter_selection(image):
    """Return all visibly selected qualities, or None while the dialog is unconfirmed."""
    if (image.shape != (1280, 720, 3) or image[494:520, 459:540].mean() < 195
            or image[375:400, 460:540].mean() > 85
            or image[734:762, 425:454].mean() >= 155):
        return None
    # The paper appears before its controls. Require the actual swatches as well.
    for (x, y), expected in SWATCHES.items():
        color = image[y - 5:y + 5, x - 5:x + 5].mean(axis=(0, 1))
        if any(abs(channel - reference) > 32 for channel, reference in zip(color, expected)):
            return None
    selected = set()
    for quality, (x, y) in CHIPS.items():
        blue, green, red = image[y - 10:y + 9, x - 4:x + 5].mean(axis=(0, 1))
        if red > 210 and red - blue > 55 and 165 < green < 220:
            selected.add(quality)
        elif min(blue, green, red) < 215 or max(blue, green, red) - min(blue, green, red) > 15:
            return None
    return frozenset(selected)


class BackpackQualityFilter:
    def __init__(self, context, capture, check_backpack):
        self.context = context
        self.capture = capture
        self.check_backpack = check_backpack

    def _wait(self, label, ready):
        deadline = time.monotonic() + TAB_READY_TIMEOUT_S
        attempt = 0
        while time.monotonic() < deadline:
            image = self.capture(f'{label}-{attempt:02d}')
            if ready(image):
                return image
            attempt += 1
            time.sleep(TAB_POLL_INTERVAL_S)
        raise RuntimeError(f'star backpack filter step unconfirmed: {label}')

    def _click(self, action):
        run_navigation_node(self.context, f'星石背包筛选-{action}', post_delay=0)

    def _open(self, section):
        self._click('打开')
        return self._wait(f'filter-{section}-opened', lambda image: filter_selection(image) is not None)

    def _backpack_ready(self, label, section):
        def ready(image):
            try:
                self.check_backpack(image, section)
            except RuntimeError:
                return False
            return True
        return self._wait(label, ready)

    def apply_orange(self, section):
        image = self._open(section)
        if filter_selection(image):
            self._click('关闭')
            raise RuntimeError('star backpack filter was already active after entering')
        self._click('橙色')
        self._wait(f'filter-{section}-orange', lambda image: filter_selection(image) == ORANGE_SELECTION)
        self._click('确认')
        return self._backpack_ready(f'filter-{section}-applied', section)


def initial_list_fits_in_view(image, geometry):
    """Prove an empty or short list from the known top after the tab is ready."""
    cards = geometry['cards']
    grid = layout(geometry)
    if cards and (not grid['row_centers'] or abs(grid['row_centers'][0] - 357) > 15
                  or any(card['completeness'] == 'partial_top' for card in cards)):
        raise RuntimeError('star backpack did not start at the first row')
    if len(cards) > 12 or any(card['completeness'] != 'complete' for card in cards):
        return False
    occupied = {(c['rowIndex'], c['columnIndex']) for c in cards}
    # A short, compact grid leaves every other card center on the plain list background.
    for row in range(5):
        y = 357 + 167 * row
        for column, x in enumerate((119, 274, 430, 585)):
            if (row, column) not in occupied:
                region = image[y - 27:min(y + 27, 1040), x - 28:x + 28]
                if (region.max(axis=2) > 125).mean() > .12:
                    raise RuntimeError('short star list has unaccounted card-sized content')
    return True
