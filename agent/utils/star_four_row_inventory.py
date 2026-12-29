"""Position-based inventory with planned row transitions and independently verified boundaries."""
from __future__ import annotations
import json,time,copy,math
from pathlib import Path
from statistics import median
import cv2
import numpy as np
from utils.star_frame_stability import StabilityFrame
from utils.star_geometry import is_inside

CALIBRATED_GAIN=((637/630)+(654/654))/2
TARGET_FIRST_ROW_CENTER_PX = 390
MAX_FORWARD_TOUCH_PX = 740
MAX_FRONTIER_REVERSE_PX = 190

def layout(geometry):
    by_row={}
    for card in geometry['cards']:
        if card['completeness']=='complete':by_row.setdefault(card['rowIndex'],[]).append(card)
    groups=[sorted(v,key=lambda c:c['columnIndex']) for _,v in sorted(by_row.items())]
    centers=[float(np.mean([c['circle']['centerY'] for c in row])) for row in groups]
    pitches=np.diff(centers).tolist();pitch=float(np.median(pitches)) if pitches else None
    b=geometry['profile']['contentBounds'];right=b['x']+b['width'];bottom=b['y']+b['height']
    field_regions=all(r['x']>=b['x'] and r['y']>=b['y'] and r['x']+r['width']<=right and r['y']+r['height']<=bottom for row in groups for c in row for r in [c[k] for k in ('discRect','nameRect','levelRect')])
    columns=all(len(row)==4 and [c['columnIndex'] for c in row]==[0,1,2,3] for row in groups)
    return {'groups':groups,'row_centers':centers,'row_pitches':pitches,'median_pitch_px':pitch,'complete_count':sum(map(len,groups)),'fields_valid':field_regions,'four_rows_valid':len(groups)==4 and columns and field_regions and pitch is not None and 145<=pitch<=185 and all(abs(v-pitch)<=8 for v in pitches)}

def forward_swipe_points(touch):
    start = 1024 if touch > 700 else 1000
    return [360, start], [360, start - touch]


def validate_swipe(begin,end):
    touch = begin[1] - end[1]
    if not 600 <= touch <= MAX_FORWARD_TOUCH_PX or (begin, end) != forward_swipe_points(touch):
        raise ValueError('four-row swipe outside calibrated safe region')


def _gain_window(samples):
    if not samples:
        return CALIBRATED_GAIN, CALIBRATED_GAIN - .025, CALIBRATED_GAIN + .025
    gain = median(samples)
    padding = .05 if len(samples) == 1 else .035
    return gain, min(samples) - padding, max(samples) + padding


def plan_forward(geometry, *, frontier_offset=None, unread_center=None, measured_gains=()):
    """Place the first unread row inside the viewport at the measured response."""
    s = layout(geometry)
    pitch = s['median_pitch_px']
    groups = s['groups']
    if (pitch is None or not 145 <= pitch <= 185 or not s['fields_valid']
            or len(groups) < 3 or any(len(row) != 4 for row in groups)
            or any(abs(v-pitch) > 8 for v in s['row_pitches'])):
        raise ValueError('forward planning requires at least three complete regular rows')
    first = s['row_centers'][0]
    bounds = geometry['profile']['contentBounds']
    relative = [(c[k]['y']-center, c[k]['y']+c[k]['height']-center)
                for row,center in zip(groups,s['row_centers']) for c in row
                for k in ('discRect','nameRect','levelRect')]
    top = min(v[0] for v in relative)
    bottom = max(v[1] for v in relative)
    gain, low, high = _gain_window(measured_gains)

    def safe_interval(center, visible, minimum, maximum):
        minimum = max(minimum, math.ceil((center+(visible-1)*pitch+bottom
                                         -(bounds['y']+bounds['height']-4))/low))
        maximum = min(maximum, math.floor((center+top-(bounds['y']+4))/high))
        return minimum, maximum

    if frontier_offset is None:
        options = [(4, 4, 'normal', 600, MAX_FORWARD_TOUCH_PX)] if s['four_rows_valid'] else []
        options.extend((offset, 4, 'bridge', 80, 599) for offset in (2, 1))
    else:
        if frontier_offset not in (3, 4):
            raise ValueError('frontier must follow three or four complete rows')
        options = [(frontier_offset, visible, 'frontier', 80, MAX_FORWARD_TOUCH_PX) for visible in (4, 3)]
    for offset, visible, mode, lower, upper in options:
        center = first+offset*pitch if unread_center is None else unread_center
        minimum, maximum = safe_interval(center, visible, lower, upper)
        if minimum <= maximum:
            break
    else:
        raise ValueError('no safe forward or bridge swipe for the current geometry; checkpoint preserved')

    phase_adjustment = first - TARGET_FIRST_ROW_CENTER_PX
    touch = max(minimum, min(maximum, round((center-TARGET_FIRST_ROW_CENTER_PX)/gain)))
    begin, end = forward_swipe_points(touch)
    plan = {'mode': mode, 'target_rows': offset if mode == 'bridge' else 4,
            'swipe_begin': begin, 'swipe_end': end,
            'touch_length_px': touch, 'calibrated_gain': gain, 'safe_touch_interval_px': [minimum,maximum],
            'first_row_phase_adjustment_px': phase_adjustment,
            'landing_center_interval_px': [center-touch*high,center-touch*low]}
    if measured_gains:
        plan['measured_gain_bounds'] = [low, high]
    if unread_center is not None:
        plan['unread_center_px'] = unread_center
    if frontier_offset is not None:
        plan['expected_row_offset'] = offset
        if offset == 4 and touch >= 600:
            plan['mode'] = 'normal'
    return plan


def initial_forward_plan(geometry):
    s = layout(geometry)
    if len(s['groups']) >= 3 and all(len(row) == 4 for row in s['groups']):
        last_row = s['groups'][-1][0]['rowIndex']
        unread_center = observed_unread_center(geometry, last_row + 1)
        if unread_center is not None and len(s['groups']) in (3, 4):
            return plan_forward(geometry, frontier_offset=len(s['groups']), unread_center=unread_center)
        return plan_forward(geometry)
    # A short initial list still uses the existing normal swipe to probe the boundary.
    return {'mode': 'normal', 'target_rows': 4, 'swipe_begin': [360,1000], 'swipe_end': [360,370],
            'touch_length_px': 630}


def frame_stability(a,b):
    """Animation settling only; this does not establish inventory position."""
    return StabilityFrame(a).compare(StabilityFrame(b))


def confirmed_no_move(*decisions):
    """Both gestures and their endpoints need unique, unchanged physical positions."""
    return len(decisions)==3 and all(isinstance(d,dict) and d.get('state')=='NO_MOVE_CANDIDATE' for d in decisions)


STAR_LEVEL_LIMITS = {'橙':60,'紫':60,'蓝':50,'绿':40,'白':30,'orange':60,'purple':60,'blue':50,'green':40,'white':30}


def _required_fields_valid(record):
    fields = record['resolved']
    name, quality, level = (fields.get(field) for field in ('name', 'quality', 'level'))
    return (isinstance(name, str) and bool(name.strip()) and quality in STAR_LEVEL_LIMITS
            and type(level) is int and 1 <= level <= STAR_LEVEL_LIMITS[quality])


def validate_fields(page):
    if not all(_required_fields_valid(record) for record in page['records']):
        raise ValueError('unconfirmed or invalid required OCR field')
    positions=[(r['row'],r['column']) for r in page['records']]
    if len(set(positions))!=len(positions):raise ValueError('duplicate position inside a page')

def _row_records(page):
    rows={}
    for r in page['records']:rows.setdefault(r['row'],[]).append(r)
    indices=sorted(rows)
    if (not rows or any(type(i) is not int or i<0 for i in indices)
            or indices!=list(range(indices[0],indices[0]+len(rows))) or len(rows)>4):
        raise ValueError('page must have consecutive visible rows')
    result=[sorted(v,key=lambda x:x['column']) for _,v in sorted(rows.items())]
    if any([r['column'] for r in row]!=(list(range(len(row))) if j==len(result)-1 else [0,1,2,3]) or not 1<=len(row)<=4 for j,row in enumerate(result)):
        raise ValueError('terminal has a missing nonfinal cell or noncontiguous last-row columns')
    return result


def _validate_grid(page):
    validate_fields(page);rows=_row_records(page);s=layout(page['geometry'])
    if not s['fields_valid'] or s['complete_count']!=len(page['records']):raise ValueError('page has invalid or missing field geometry')
    if len(rows)>1 and (not 145<=s['median_pitch_px']<=185 or any(abs(v-s['median_pitch_px'])>8 for v in s['row_pitches'])):
        raise ValueError('page row spacing is not a regular grid')
    return rows,s


def _tail_anchor(before,after,old,new):
    """Only name glyphs anchor complete cards; shared discs never identify them."""
    geometric=old['card']['circle']['centerY']-new['card']['circle']['centerY']
    dx=new['card']['circle']['centerX']-old['card']['circle']['centerX']
    return _text_anchor(before,after,old,geometric,dx)


def _row_contrast_ncc(template,target):
    # The fixed top/bottom viewport fade changes gain and offset by scanline.
    # Remove that photometric change while preserving every horizontal pixel.
    a=template.astype(np.float32);b=target.astype(np.float32)
    a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    sa=np.sqrt(np.mean(a*a,1));sb=np.sqrt(np.mean(b*b,1))
    valid=(sa>max(5,.25*sa.max()))&(sb>max(5,.25*sb.max()))
    if int(valid.sum())<8:return -1.
    scores=np.mean(a[valid]*b[valid],1)/(sa[valid]*sb[valid])
    return float(np.average(scores,weights=sa[valid]))


def _text_anchor(before,after,record,geometric,dx=0):
    r=record['card']['nameRect'];x,y,w,h=(int(r[k]) for k in ('x','y','width','height'))
    tx=int(round(x+dx));ty=int(round(y-geometric));margin=6
    left=max(0,tx-margin);top=max(272,ty-margin);right=min(720,tx+w+margin);bottom=min(1044,ty+h+margin)
    if bottom<=top or right<=left:return None
    template=before[y:y+h,x:x+w];target=after[top:bottom,left:right]
    if template.size==0 or target.shape[0]<h or target.shape[1]<w:return None
    template=cv2.cvtColor(template,cv2.COLOR_BGR2GRAY)
    target=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    if float(template.std())<5:return None
    raw=cv2.matchTemplate(target,template,cv2.TM_CCOEFF_NORMED)
    _,ncc,_,(px,py)=cv2.minMaxLoc(raw)
    if ncc<.97:
        # The independently tested boundary criterion tolerates scanline fade.
        # These scores are not ranked against raw NCC or against other offsets.
        template=cv2.GaussianBlur(template,(3,3),0);target=cv2.GaussianBlur(target,(3,3),0)
        ncc,px,py=max((_row_contrast_ncc(template,target[yy:yy+h,xx:xx+w]),xx,yy)
                      for yy in range(target.shape[0]-h+1) for xx in range(target.shape[1]-w+1))
    return {'ncc':float(ncc),'threshold':.97,'upward_shift_px':float(y-top-py),
            'horizontal_shift_px':float(x-left-px)}


def _boundary_name_anchor(before,after,record,geometric):
    """Clipped predecessor text is an anchor, never an additional instance."""
    return _text_anchor(before,after,record,geometric)


def _partial_row_anchors(previous,current,before,after,offset,geometric):
    """Raw geometry retains partial rows; anchors never supply instance fields.

    Offsets count from each page's first *complete* row, not geometry row zero.
    A common partial row must have all four name columns independently verified.
    """
    old_first=min(r['row'] for r in previous['records'])
    new_first=min(r['row'] for r in current['records'])
    old={};new={}
    for card in previous['geometry']['cards']:
        old.setdefault(card['rowIndex']-old_first,{})[card['columnIndex']]=card
    for card in current['geometry']['cards']:
        new.setdefault(card['rowIndex']-new_first,{})[card['columnIndex']]=card
    b=previous['geometry']['profile']['contentBounds']
    for row,columns in old.items():
        targets=new.get(row-offset,{})
        if sorted(columns)!=[0,1,2,3] or sorted(targets)!=[0,1,2,3]:continue
        if all(columns[c]['completeness']=='complete' and targets[c]['completeness']=='complete' for c in columns):continue
        anchors=[]
        for col,card in sorted(columns.items()):
            # Clip source text to the existing content bounds for positional
            # evidence only. This does not upgrade the card's completeness.
            rect=card['nameRect'];top=max(rect['y'],b['y']);bottom=min(rect['y']+rect['height'],b['y']+b['height'])
            if bottom-top<8:break
            clipped={**card,'nameRect':{**rect,'y':top,'height':bottom-top}}
            dx=targets[col]['circle']['centerX']-card['circle']['centerX']
            anchor=_text_anchor(before,after,{'card':clipped},geometric,dx)
            if (anchor is None or anchor['ncc']<anchor['threshold']
                    or abs(anchor['upward_shift_px']-geometric)>6 or abs(anchor['horizontal_shift_px'])>3):break
            anchors.append(anchor)
        if len(anchors)==4 and max(a['upward_shift_px'] for a in anchors)-min(a['upward_shift_px'] for a in anchors)<=3:
            return anchors
    return []


def _reliable_field(record,key):
    value=record.get('resolved',{}).get(key)
    if value is None:return False
    if key=='quality':
        evidence=record.get('quality',record.get('card',{}).get('qualityEvidence',{}))
        return evidence.get('quality')==value and evidence.get('confidence',0)>=.5
    evidence=record.get('fields',{}).get(key,{})
    # Same raw-confidence floor used by the ROI recognizer; its resolver also
    # scales confidence, so a raw .99 single reading normally becomes .89/.90.
    return (evidence.get('confidence',0)>=.8 and evidence.get('max_raw_confidence',0)>=.9
            and not evidence.get('low_confidence',False))


def field_conflicts(old,new):
    """Normalized fields can veto identity, never establish it."""
    return [key for key in ('name','level','quality')
            if _reliable_field(old,key) and _reliable_field(new,key) and old['resolved'][key]!=new['resolved'][key]]


def _geometry_rows(page):
    rows = {}
    for card in page['geometry']['cards']:
        rows.setdefault(card['rowIndex'], []).append(card)
    return rows


def _row_center(cards):
    return float(np.median([card['circle']['centerY'] for card in cards]))


def _frontier_position(previous, current, before, after, plan, previous_base, pitch):
    """Map the first geometry row using projected name pixels, including clipped rows."""
    old_rows, new_rows = _geometry_rows(previous), _geometry_rows(current)
    old_first = min(record['row'] for record in previous['records'])
    new_first = min(new_rows)
    old_center, new_center = _row_center(old_rows[old_first]), _row_center(new_rows[new_first])
    bounds = current['geometry']['profile']['contentBounds']
    top, bottom = bounds['y'], bounds['y'] + bounds['height']
    low, high = plan.get('frontier_shift_bounds_px', (2, plan['touch_length_px'] * 1.3 + 16))
    phase = old_center - new_center
    offsets = range(math.ceil((low - phase - 6) / pitch), math.floor((high - phase + 6) / pitch) + 1)
    matches = []
    for offset in offsets:
        base = previous_base + offset
        if base < 0:
            continue
        projected_shift = phase + offset * pitch
        shifts = []
        for cards in old_rows.values():
            if {card['columnIndex'] for card in cards} != {0, 1, 2, 3}:
                continue
            if any(not is_inside(card['nameRect'], bounds)
                   or card['nameRect']['y'] - projected_shift < top
                   or card['nameRect']['y'] + card['nameRect']['height'] - projected_shift > bottom
                   for card in cards):
                continue
            for card in cards:
                anchor = _text_anchor(before, after, {'card': card}, projected_shift)
                if (anchor is None or anchor['ncc'] < anchor['threshold']
                        or abs(anchor['upward_shift_px'] - projected_shift) > 6
                        or abs(anchor['horizontal_shift_px']) > 3):
                    break
                shifts.append(anchor['upward_shift_px'])
            else:
                continue
            break
        else:
            if shifts and max(shifts) - min(shifts) <= 3:
                shift = float(np.median(shifts))
                if low <= shift <= high:
                    matches.append((base, shift))
    return matches[0] if len(matches) == 1 else None


def _edge_problem(cards, records, bounds):
    top, bottom = bounds['y'], bounds['y'] + bounds['height']
    if any(card['completeness'] == 'partial_top' for card in cards):
        return 'top'
    if any(card['completeness'] == 'partial_bottom' for card in cards):
        return 'bottom'
    for record in records:
        card = record['card']
        if _required_fields_valid(record) and not any(field.get('low_confidence', False)
                                                      for field in record['fields'].values()):
            continue
        if card['levelRect']['y'] <= top + 20:
            return 'top'
        name = card['nameRect']
        if name['y'] + name['height'] >= bottom - 20:
            return 'bottom'
    return None


def _page_for_rows(page, rows):
    geometry = {**page['geometry'],
                'cards': [card for card in page['geometry']['cards'] if card['rowIndex'] in rows]}
    return {**page, 'geometry': geometry,
            'records': [record for record in page['records'] if record['row'] in rows]}


def observed_unread_center(geometry, row):
    cards = [card for card in geometry['cards'] if card['rowIndex'] == row]
    columns = sorted(card['columnIndex'] for card in cards)
    if columns and columns == list(range(len(columns))):
        return _row_center(cards)
    return None


def has_clipped_bottom(page):
    last_read = max((record['row'] for record in page['records']), default=-1)
    return any(card['completeness'] == 'partial_bottom' and card['rowIndex'] >= last_read
               for card in page['geometry']['cards'])


def assess_frontier(previous, current, before, after, plan, *, previous_base, next_row):
    """Triage an edge landing before strict field and resulting inventory validation."""
    clipped_bottom = has_clipped_bottom(current)
    if not clipped_bottom and 'frontier_shift_bounds_px' not in plan:
        current_layout = layout(current['geometry'])
        expected = plan.get('landing_center_interval_px')
        if current_layout['four_rows_valid'] and len(current['records']) == 16:
            first_center = current_layout['row_centers'][0]
            if plan['mode'] == 'bridge' or (expected and expected[0] <= first_center <= expected[1]
                    and all(_required_fields_valid(record) for record in current['records'])
                    and not any(card['completeness'] == 'partial_top' for card in current['geometry']['cards'])):
                return None  # The existing position checks handle a clean landing without a second anchor pass.
    old_layout = layout(previous['geometry'])
    pitch = old_layout['median_pitch_px']
    card_rows = _geometry_rows(current)
    if pitch is None or not 145 <= pitch <= 185 or not card_rows or not previous['records']:
        return None
    position = _frontier_position(previous, current, before, after, plan, previous_base, pitch)
    if position is None:
        return None
    base, shift = position
    first = min(card_rows)
    local_frontier = first + next_row - base
    bounds = current['geometry']['profile']['contentBounds']
    frontier_center = (_row_center(card_rows[local_frontier]) if local_frontier in card_rows
                       else _row_center(card_rows[first]) + (next_row - base) * pitch)
    result = {'physical_base': base, 'shift_px': shift, 'frontier_center_px': frontier_center,
              'page': None, 'correction_px': None, 'reason': 'unconfirmed_fields_or_tail'}
    if base > next_row:
        return {**result, 'correction_px': min(-12, frontier_center - TARGET_FIRST_ROW_CENTER_PX),
                'reason': 'skipped_frontier'}

    record_rows = {}
    for record in current['records']:
        record_rows.setdefault(record['row'], []).append(record)
    good_rows = []
    edge = None
    for row in range(local_frontier, local_frontier + 4):
        cards, records = card_rows.get(row, ()), record_rows.get(row, ())
        edge = _edge_problem(cards, records, bounds)
        if (edge is not None or sorted(record['column'] for record in records) != [0, 1, 2, 3]
                or not all(_required_fields_valid(record) for record in records)):
            break
        good_rows.append(row)

    if len(good_rows) >= 3:
        if len(good_rows) == 3 and edge is None and row == max(card_rows):
            columns = sorted(card['columnIndex'] for card in cards)
            if 0 < len(columns) < 4 and columns == list(range(len(columns))):
                return None  # The existing tail probes resolve a genuinely short final row.
        if (len(good_rows) == 4 and len(current['records']) == 16 and base == next_row
                and not clipped_bottom and 'frontier_shift_bounds_px' not in plan):
            return None  # Keep the normal checked transition for an already complete landing.
        candidate = _page_for_rows(current, set(good_rows))
        _validate_grid(candidate)
        next_unread = local_frontier + len(good_rows)
        following = card_rows.get(next_unread, ())
        next_center = observed_unread_center(current['geometry'], next_unread)
        if next_center is not None:
            projected = _row_center(card_rows[good_rows[-1]]) + pitch
            if abs(next_center - projected) > 8:
                next_center = projected
        return {**result, 'page': candidate, 'correction_px': 0, 'reason': 'contiguous_new_rows',
                'next_unread_center_px': next_center,
                'next_row_clipped_bottom': len(following) == 4 and any(
                    card['completeness'] == 'partial_bottom' for card in following)}
    if edge is None:
        return result
    correction = frontier_center - TARGET_FIRST_ROW_CENTER_PX
    correction = min(-12, correction) if edge == 'top' else max(12, correction)
    return {**result, 'correction_px': correction, 'reason': f'{edge}_obstruction'}


def frontier_correction_swipe(correction_px, measured_gains=()):
    if correction_px > 0:
        gain, _, high = _gain_window(measured_gains)
        # Aim at the unread row with a whole swipe. Leave extra room above it
        # if the touch response is at the high end of the measured range.
        reach = max(80, math.floor((correction_px + 20) / high))
        touch = min(MAX_FORWARD_TOUCH_PX, reach, max(80, round(correction_px / gain)))
        begin, end = forward_swipe_points(touch)
        limit = min(MAX_FORWARD_TOUCH_PX, reach)
    else:
        touch = min(MAX_FRONTIER_REVERSE_PX, max(24, math.ceil(-correction_px / CALIBRATED_GAIN)))
        begin, end = [360, 388], [360, 388 + touch]
        limit = MAX_FRONTIER_REVERSE_PX
    return {'mode': 'frontier_correction', 'target_rows': 0, 'swipe_begin': begin,
            'swipe_end': end, 'touch_length_px': touch, 'target_content_shift_px': correction_px,
            'maximum_retry_touch_px': limit}


def retry_swipe(plan):
    """Choose a different bounded amplitude without changing swipe direction."""
    touch = plan['touch_length_px']
    begin, end = plan['swipe_begin'], plan['swipe_end']
    mode = plan['mode']
    reverse = end[1] > begin[1]
    lower, upper = plan.get('safe_touch_interval_px', (80, MAX_FORWARD_TOUCH_PX))
    if mode == 'bridge':
        upper = min(upper, 599)
    elif mode == 'recovery':
        upper = min(1040 - begin[1], touch + 64)
    elif mode == 'frontier_correction':
        lower = 24 if reverse else 80
        upper = plan['maximum_retry_touch_px']
    step = min(64, max(24, round(touch * .12)))
    # Shortening by one step is safe when there is no room for a longer trial:
    # the first unread row cannot move farther above the viewport.
    alternate = min(touch+step, upper) if upper-touch >= 16 else max(lower, touch-step)
    if alternate == touch:
        alternate = max(24 if reverse else 80, touch-step)
    if alternate == touch:
        alternate = upper
    if alternate == touch:
        return None
    if reverse:
        end = [begin[0], begin[1] + alternate]
    else:
        begin, end = forward_swipe_points(alternate)
    retry = {**plan, 'swipe_begin': begin, 'swipe_end': end, 'touch_length_px': alternate,
             'retry_of_touch_px': touch}
    if mode == 'normal' and alternate < 600:
        retry['mode'] = 'frontier'
    if 'landing_center_interval_px' in retry:
        low, high = retry.get('measured_gain_bounds', (CALIBRATED_GAIN-.025, CALIBRATED_GAIN+.025))
        left, right = retry['landing_center_interval_px']
        delta = alternate-touch
        retry['landing_center_interval_px'] = [left-delta*high, right-delta*low]
    return retry


class BoundaryPositionError(ValueError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def _boundary_matches(previous, current, before, after, touch_length, offsets, *, evidence=None, shift_bounds=None):
    """Find visual correspondence for shortened swipes and stationary views."""
    old_rows = _row_records(previous)
    new_rows = _row_records(current)
    old_centers = layout(previous['geometry'])['row_centers']
    new_centers = layout(current['geometry'])['row_centers']
    pitches = np.diff(old_centers if len(old_centers) > 1 else new_centers)
    pitch = float(np.median(pitches)) if len(pitches) else None
    minimum, maximum = shift_bounds if shift_bounds is not None else (-3, touch_length*1.2+10)
    required = min(4, len(previous['records']), len(current['records']))
    matches = []
    for offset in offsets:
        candidate={'row_offset':offset}
        if evidence is not None:
            evidence.append(candidate)
        if pitch is None and offset != 0:
            candidate['reason']='row_pitch_unavailable'
            continue
        geometric = old_centers[0]+offset*(pitch or 0)-new_centers[0]
        candidate['geometry_shift_px']=geometric
        if not minimum <= geometric <= maximum:
            candidate['reason']='motion_out_of_range'
            continue
        pairs = [(old,new) for j,row in enumerate(new_rows) if 0 <= offset+j < len(old_rows)
                 for new in row for old in old_rows[offset+j] if old['column'] == new['column']]
        # Even a high-confidence OCR disagreement on a visibly stationary
        # page must be reported, rather than turning that swipe into an advance.
        if offset and any(field_conflicts(old,new) for old,new in pairs):
            candidate['reason']='overlap_field_conflict'
            continue
        if not pairs and offset == len(old_rows) and len(old_rows[-1]) == 4:
            candidates = (_text_anchor(before,after,old,geometric) for old in old_rows[-1])
        else:
            candidates = (_tail_anchor(before,after,old,new) for old,new in pairs)
        anchors = []
        for anchor in candidates:
            if (anchor is None or anchor['ncc'] < anchor['threshold']
                    or abs(anchor['upward_shift_px']-geometric) > 6
                    or abs(anchor['horizontal_shift_px']) > 3):
                candidate['reason']='name_anchor_unavailable' if anchor is None else 'name_anchor_mismatch'
                if anchor is not None:
                    candidate['rejected_anchor']=anchor
                break
            anchors.append(anchor)
        else:
            if len(anchors) < required:
                anchors.extend(_partial_row_anchors(previous,current,before,after,offset,geometric))
            shifts = [a['upward_shift_px'] for a in anchors]
            if len(anchors) < required:
                candidate['reason']='insufficient_name_anchors'
            elif max(shifts)-min(shifts) > 3:
                candidate['reason']='inconsistent_name_shifts'
            else:
                name_shift=float(np.median(shifts))
                candidate.update(reason='matched',name_shift_px=name_shift)
                matches.append((offset,geometric,name_shift))
        candidate['anchor_count']=len(anchors)
    return matches


def classify_boundary(previous, current, before, after, plan, *, extra_touch=0,
                      defer_ambiguous_advance=False):
    """Verify shortened or stationary swipes against the existing tail evidence."""
    target_rows = plan.get('expected_row_offset', plan['target_rows'])
    touch_length = plan['touch_length_px'] + extra_touch
    current_layout = layout(current['geometry'])
    partial = not current_layout['four_rows_valid']
    candidates=[]
    short = _boundary_matches(previous, current, before, after, touch_length, range(target_rows), evidence=candidates)
    matches = short + _boundary_matches(previous, current, before, after, touch_length, range(target_rows,5), evidence=candidates)
    evidence={'previous_page':previous['sourceImageId'],'current_page':current['sourceImageId'],
              'matched_offsets':[offset for offset,_,_ in matches],'candidates':candidates}
    if not short and not partial and target_rows == 4:
        # The old last row may still have visible name text at the top,
        # even if its circle is clipped out of the new page's full rows.
        if matches:
            return {'state': 'MOVED', 'basis': 'plan', 'row_offset': 4}
        if candidates[-1]['reason'] in ('name_anchor_mismatch','inconsistent_name_shifts'):
            return {'state': 'RECOVERY_REQUIRED', 'basis': 'boundary', 'position_evidence': evidence}
        return None
    old = {(r['row'],r['column']):r['resolved'] for r in previous['records']}
    new = {(r['row'],r['column']):r['resolved'] for r in current['records']}
    stationary = (any(offset == 0 and max(abs(geometric),abs(anchor)) <= 2
                      for offset,geometric,anchor in short) and old.keys() == new.keys())
    if stationary:
        if old != new:
            raise BoundaryPositionError('stationary boundary OCR disagrees; checkpoint preserved',evidence)
        if len(matches) > 1:
            return {'state': 'TERMINAL_CANDIDATES', 'basis': 'boundary',
                    'row_offsets': evidence['matched_offsets'], 'position_evidence': evidence,
                    'stationary_alias': True}
    if partial and len(matches) != 1:
        # A short final row of fully visible cards can be a terminal page.
        # A clipped row still needs the existing unique position evidence.
        if (len(matches) > 1 and len(current_layout['groups'][-1]) < 4
                and all(c['completeness'] != 'partial_bottom' for c in current['geometry']['cards'])):
            return {'state': 'TERMINAL_CANDIDATES', 'basis': 'boundary',
                    'row_offsets':evidence['matched_offsets'],'position_evidence':evidence}
        return {'state': 'RECOVERY_REQUIRED', 'basis': 'boundary', 'position_evidence': evidence}
    if len(matches) == 1:
        return {'state': 'NO_MOVE_CANDIDATE' if stationary else 'MOVED',
                'basis': 'boundary', 'row_offset': matches[0][0]}
    if not partial and target_rows == 4 and any(offset==target_rows for offset,_,_ in matches):
        if defer_ambiguous_advance:
            return {'state': 'TERMINAL_CANDIDATES', 'basis': 'boundary',
                    'row_offsets': evidence['matched_offsets'], 'position_evidence': evidence,
                    'ambiguous_advance': True}
        # A regular landing can share periodic name pixels with shorter
        # offsets. In this case the normal calibrated motion check breaks
        # the tie. Stationary and partial boundaries were handled above.
        return None
    return {'state': 'RECOVERY_REQUIRED', 'basis': 'boundary', 'position_evidence': evidence}


def classify_scan_transition(previous, current, before, after, plan, *, extra_touch=0,
                             defer_ambiguous_advance=False):
    """Apply planned rows outside verified list boundaries."""
    _, current_layout = _validate_grid(current)
    decision = classify_boundary(previous, current, before, after, plan, extra_touch=extra_touch,
                                 defer_ambiguous_advance=defer_ambiguous_advance)
    first = current_layout['row_centers'][0]
    if decision is None:
        # Four-row steps can leave no shared readable cards. In that case,
        # exclude other row counts using the calibrated motion and observed phase.
        prior = layout(previous['geometry'])
        pitch = prior['median_pitch_px']
        touch = plan['touch_length_px'] + extra_touch
        offsets = []
        if pitch is not None:
            measured_low, measured_high = plan.get('measured_gain_bounds', (CALIBRATED_GAIN, CALIBRATED_GAIN))
            low = touch * min(CALIBRATED_GAIN - .10, measured_low) - 6
            high = touch * max(CALIBRATED_GAIN + .10, measured_high) + 6
            phase = prior['row_centers'][0] - first
            offsets = list(range(max(0, math.ceil((low-phase)/pitch)), math.floor((high-phase)/pitch)+1))
        if offsets == [plan.get('expected_row_offset', plan['target_rows'])]:
            decision = {'state': 'MOVED', 'basis': 'plan', 'row_offset': offsets[0]}
        else:
            decision = {'state': 'RECOVERY_REQUIRED', 'basis': 'plan', 'plausible_row_offsets': offsets}
    elif decision['basis'] != 'plan':
        return decision
    landing = plan.get('landing_center_interval_px')
    if not extra_touch and landing is not None:
        decision['landing'] = {
            'first_row_center_px': first,
            'expected_center_interval_px': landing,
            'error_from_expected_center_px': first - (landing[0]+landing[1])/2,
        }
    return decision


def verify_recovery(previous, unresolved, recovery, before, after, reverse, *, forward_touch, reverse_touch):
    """Find a unique pair of signed offsets using both sides of the reverse view."""
    _validate_grid(recovery)
    max_forward = forward_touch*1.5+10
    max_reverse = reverse_touch*1.5+10
    left_evidence, right_evidence = [], []
    left = _boundary_matches(previous, recovery, before, reverse, forward_touch, range(-3,5),
                             evidence=left_evidence, shift_bounds=(-max_reverse,max_forward))
    right = _boundary_matches(recovery, unresolved, reverse, after, reverse_touch, range(4),
                              evidence=right_evidence, shift_bounds=(2,max_reverse))
    candidates = [
        {'recovered_offset': left_offset, 'pending_offset': left_offset+right_offset,
         'reverse_rows': right_offset, 'forward_shift_px': left_shift+right_shift,
         'reverse_shift_px': right_shift}
        for left_offset, _, left_shift in left
        for right_offset, _, right_shift in right
        if left_offset+right_offset >= 0 and -3 <= left_shift+right_shift <= max_forward
    ]
    if len(candidates) != 1:
        raise BoundaryPositionError(
            f'position recovery has {len(candidates)} verified row mappings; checkpoint preserved',
            {'checkpoint_to_reverse': left_evidence, 'reverse_to_pending': right_evidence,
             'candidates': candidates})
    return candidates[0]


def verify_recovery_anchor(previous, current, before, after, *, previous_base, forward_touch, reverse_touch):
    """Recover a verified window when the suspect page cannot safely be merged."""
    pitch = layout(previous['geometry'])['median_pitch_px']
    bounds = (-reverse_touch * 1.5 - 10, forward_touch * 1.5 + 10)
    rows = _geometry_rows(current)
    position = (_frontier_position(previous, current, before, after,
                                  {'frontier_shift_bounds_px': bounds, 'touch_length_px': forward_touch},
                                  previous_base, pitch) if pitch and rows else None)
    if position is None:
        raise BoundaryPositionError('position recovery could not anchor the new screenshot; checkpoint preserved',
                                    {'previous_base': previous_base, 'shift_bounds_px': list(bounds)})
    by_row = {}
    for record in current['records']:
        by_row.setdefault(record['row'], []).append(record)
    usable = {row for row, records in by_row.items()
              if sorted(record['column'] for record in records) == [0, 1, 2, 3]
              and all(_required_fields_valid(record) for record in records)}
    projected = _page_for_rows(current, usable)
    verified_rows, _ = _validate_grid(projected)
    if len(verified_rows) < 3:
        raise ValueError('position recovery did not expose three verified rows; checkpoint preserved')
    base = position[0] + min(usable) - min(rows)
    return projected, base, position[1]


def recovery_swipe(geometry,predecessor,*,target_rows):
    """A bounded reverse probe; its response is independent of forward calibration."""
    current=layout(geometry);prior=layout(predecessor)
    pitch=current['median_pitch_px'] if current['median_pitch_px'] is not None else prior['median_pitch_px']
    if pitch is None or not 145<=pitch<=185:raise ValueError('recovery needs calibrated row spacing')
    profile=geometry['profile'];bounds=profile['contentBounds']
    if (profile.get('imageWidth'),profile.get('imageHeight'))!=(720,1280):raise ValueError('recovery requires the supported 720x1280 frame')
    if target_rows not in (1,2):raise ValueError('bounded recovery requires one or two rows')
    # This is a reverse probe estimate, not a sample of the normal forward gain.
    touch=int(round(target_rows*pitch/CALIBRATED_GAIN));x=int(round(bounds['x']+bounds['width']/2));y=int(round(bounds['y']+.7*pitch))
    if not bounds['y']<y<y+touch<bounds['y']+bounds['height']:raise ValueError('two-row recovery exceeds the content viewport')
    return {'mode':'recovery','swipe_begin':[x,y],'swipe_end':[x,y+touch],'swipe_duration_ms':600,'swipe_end_hold_ms':600,
            'row_pitch_px':pitch,'target_rows':target_rows,'reverse_probe_gain_estimate':CALIBRATED_GAIN,'touch_length_px':touch}


class PositionInventory:
    def __init__(self,section):
        if section not in ('main','support'):raise ValueError('invalid section')
        self.section=section;self.items=[];self.positions={};self.next_row=0;self.last_page=None;self.last_base=None;self.observation_count=0;self.tail_diagnostics=[];self.pending_terminal=None
    def _append(self,record,physical_row,tail):
        key=(physical_row,record['column'])
        if key in self.positions:raise ValueError('position already accepted')
        value={'section':self.section,'captureOrder':len(self.items)+1,'sourceImageId':record['sourceImageId'],'sourceRow':record['row'],'sourceColumn':record['column'],'physicalRow':physical_row,'name':record['resolved']['name'],'level':record['resolved']['level'],'quality':record['resolved']['quality'],'confidence':{k:record['fields'][k]['confidence'] for k in ('name','level')},'fromTail':tail}
        value['ocrConfidence']={k:record['fields'][k]['max_raw_confidence'] for k in ('name','level')}
        self.positions[key]=value;self.items.append(value)
    def accept_normal(self,page):
        validate_fields(page);s=layout(page['geometry'])
        if not s['four_rows_valid'] or len(page['records'])!=16:raise ValueError('normal page must contain four complete four-column rows')
        base=self.next_row
        for j,row in enumerate(_row_records(page)):
            for r in row:self._append(r,base+j,False)
        self.next_row+=4;self.last_base=base;self.last_page=page;self.observation_count+=len(page['records'])
        return {'accepted':16,'duplicates':0,'tail_new':0}
    def accept_initial(self,page):
        if self.items:raise ValueError('initial page already accepted')
        rows,s=_validate_grid(page)
        if rows[0][0]['row']!=0:raise ValueError('initial checkpoint has an unseen leading physical row')
        if s['four_rows_valid']:return self.accept_normal(page)
        for j,row in enumerate(rows):
            for r in row:self._append(r,j,False)
        self.next_row=len(rows);self.last_base=0;self.last_page=page;self.observation_count+=len(page['records'])
        return {'accepted':len(page['records']),'duplicates':0,'tail_new':0}
    def accept_moved(self,page,target_rows):
        if target_rows not in (1,2,3,4):
            raise ValueError('forward plan requires one to four rows')
        _,s=_validate_grid(page)
        if self.last_page is None:raise ValueError('no predecessor for moved page')
        base=self.last_base+target_rows
        # A four-row swipe after recovery can still overlap the accepted frontier.
        if target_rows==4 and s['four_rows_valid'] and base==self.next_row:
            self.accept_normal(page)
            return {'new_count':16,'duplicate_count':0,'final_count':len(self.items),
                    'physical_base':base,'row_offset':target_rows}
        return self._accept_at(page,base,target_rows)

    def accept_frontier(self, page):
        rows, _ = _validate_grid(page)
        if self.last_base is None or len(rows) not in (3, 4) or any(len(row) != 4 for row in rows):
            raise ValueError('frontier commit requires three or four complete new rows')
        base = self.next_row
        offset = base - self.last_base
        if len(rows) == 4:
            self.accept_normal(page)
            return {'new_count': 16, 'duplicate_count': 0, 'final_count': len(self.items),
                    'physical_base': base, 'row_offset': offset}
        return self._accept_at(page, base, offset, tail=False)

    def accept_recovery_anchor(self, page, base):
        return self._accept_at(page, base, base - self.last_base, tail=False)

    def _merge_footprint(self,page,base):
        # base is the physical first COMPLETE row. Keep source geometry indices
        # unchanged; enumerate consecutive complete rows only after mapping.
        validate_fields(page);duplicates=[];new=[]
        if base<0:raise ValueError('physical row cannot precede the initial checkpoint')
        for j,row in enumerate(_row_records(page)):
            for r in row:
                key=(base+j,r['column']);prior=self.positions.get(key)
                if prior is not None:
                    if any(prior[k]!=r['resolved'][k] for k in ('name','level','quality')):raise ValueError('positional duplicate has conflicting OCR fields')
                    duplicates.append({'observation':r['occurrenceId'],'prior_capture_order':prior['captureOrder'],'physical_row':key[0],'column':key[1]})
                else:new.append((r,key[0]))
        # Check the whole proposed footprint before changing a single instance.
        keys=set(self.positions)|{(row,r['column']) for r,row in new}
        last=max((row for row,col in keys),default=-1)
        for row in range(last+1):
            cols=sorted(col for rr,col in keys if rr==row)
            if cols!=(list(range(len(cols))) if row==last else [0,1,2,3]) or not cols:
                raise ValueError('page would leave a gap in the accepted inventory')
        return duplicates,new,last

    def preview_terminal(self,page,row_offset):
        """Count a possible terminal merge using the same checks as the actual merge."""
        rows,_=_validate_grid(page)
        if self.last_page is None:raise ValueError('no predecessor for terminal merge')
        base=self.last_base+row_offset
        duplicates,new,last=self._merge_footprint(page,base)
        # A confirmed short tail must cover the accepted frontier, including
        # the rightmost occupied column; a prior recovery can put it off-screen.
        if last!=base+len(rows)-1 or any((last,col) in self.positions for col in range(len(rows[-1]),4)):
            raise ValueError('terminal candidate ends before the accepted inventory frontier')
        return {'row_offset':row_offset,'duplicate_count':len(duplicates),'new_count':len(new),
                'section_count':len(self.items)+len(new)}

    def _merge_at(self,page,base,row_offset,*,tail=True):
        duplicates,new,last=self._merge_footprint(page,base)
        for r,row in new:self._append(r,row,tail)
        self.observation_count+=len(page['records']);self.next_row=last+1
        result={'sourceImageId':page['sourceImageId'],'physical_base':base,'row_offset':row_offset,'duplicate_count':len(duplicates),'new_count':len(new),
                'duplicates':duplicates,'final_count':len(self.items)}
        if tail:
            self.tail_diagnostics.append(result)
        return result
    def merge_terminal(self,page,row_offset):
        _validate_grid(page)
        if self.last_page is None:raise ValueError('no predecessor for terminal merge')
        base=self.last_base+row_offset
        return self._accept_at(page,base,row_offset)

    def _accept_at(self,page,base,row_offset,*,tail=True):
        result=self._merge_at(page,base,row_offset,tail=tail)
        self.last_page=page;self.last_base=base
        return result

    def recover_page(self,unresolved,recovery,*,recovered_offset,pending_offset):
        """Merge both page footprints at their verified offsets atomically."""
        if self.last_base is None:
            raise ValueError('no predecessor for recovery')
        if pending_offset < max(0,recovered_offset):
            raise ValueError('invalid verified recovery offsets')
        pending = self.last_base + pending_offset
        base = self.last_base + recovered_offset
        if base < 0:
            raise ValueError('physical row cannot precede the initial checkpoint')
        _validate_grid(unresolved)
        recovery_rows,_ = _validate_grid(recovery)
        if len(recovery_rows)<3 or any(len(row)!=4 for row in recovery_rows):
            raise ValueError('recovery needs at least three complete four-column rows')
        trial = copy.deepcopy(self)
        recovered = trial._merge_at(recovery,base,recovered_offset)
        resolved = trial._merge_at(unresolved,pending,pending_offset)
        trial.last_page = recovery
        trial.last_base = base
        self.__dict__.update(trial.__dict__)
        return {'resumed_base':base,'unresolved_base':pending,
                'new_count':recovered['new_count']+resolved['new_count'],
                'duplicate_count':recovered['duplicate_count']+resolved['duplicate_count'],
                'final_count':len(self.items),'recovery_page':recovered,'unresolved_page':resolved}


class PageStore:
    def __init__(self,out):self.out=Path(out);self.out.mkdir(exist_ok=True,parents=True);self.index=[]
    def save(self,page):
        started=time.perf_counter();name=page['sourceImageId']+'.json'
        with (self.out/name).open('x',encoding='utf-8') as f:json.dump(page,f,ensure_ascii=False,separators=(',',':'))
        entry={'file':name,'image':page['sourceImageId'],'status':page['status'],'records':len(page.get('records',[]))}
        with (self.out/'checkpoints.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(entry,ensure_ascii=False)+'\n')
        entry['save_ms']=(time.perf_counter()-started)*1000;self.index.append(entry);return entry
