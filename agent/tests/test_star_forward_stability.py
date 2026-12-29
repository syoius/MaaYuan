from contextlib import nullcontext
from pathlib import Path
from threading import current_thread
from types import MethodType
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch
import copy
import cv2
import json
import numpy as np
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'agent'))

from custom.action import star_full_local_ocr_shadow as production
from star_fixture_inputs import synthetic_page
from utils.star_four_row_inventory import PositionInventory
from utils.star_frame_stability import NameStability
from utils.star_frame_stability import glyph_motion
from utils.star_frame_stability import name_motion


class Clock:
    def __init__(self):self.value=100.;self.sleeps=[]
    def perf_counter(self):return self.value
    def sleep(self,seconds):self.sleeps.append(seconds);self.value+=seconds

def owner_for(offsets):
    page,image=synthetic_page()
    values=sorted(set([0]+list(offsets)));images={v:np.roll(image,v,axis=0) for v in values}
    tags={id(im):v for v,im in images.items()};source=iter(offsets);clock=Clock();captures=[]
    def capture(label):
        value=next(source);clock.value+=.01;captures.append((label,clock.value))
        return images[value]
    motion=Mock(side_effect=lambda a,b:{'reliable':True,'dx':0.,'dy':float(b.offset-a.offset)})
    def stability(a,b):
        shift=b.offset-a.offset
        return {'stable':abs(shift)<=2,'ncc':1.,'shift_px':[0.,float(shift)],'response':1.}
    def prepare(im, previous=None, *, defer_names=False):
        frame=SimpleNamespace(offset=tags[id(im)])
        frame.compare=lambda other:stability(frame,other)
        return frame
    owner=SimpleNamespace(check=lambda:None,check_backpack=lambda *args:None,capture=capture,
        ocr_backend=SimpleNamespace(geometry=Mock(side_effect=AssertionError('full geometry before settling'))))
    return owner,clock,images[0],motion,Mock(side_effect=prepare),captures

def moving_names(shift):
    page, _ = synthetic_page()
    geometry = page['geometry']
    background = np.full((1280, 720, 3), 28, np.uint8)
    for card in geometry['cards']:
        circle = card['circle']
        circle['radius'] = 56
        center = circle['centerX'], circle['centerY']
        cv2.circle(background, center, 50, (130, 42, 68), -1, cv2.LINE_AA)
        cv2.circle(background, center, 56, (211, 170, 105), 3, cv2.LINE_AA)
    before, after = background.copy(), background.copy()
    for i, card in enumerate(geometry['cards']):
        rect = card['nameRect']
        x, y = rect['x'] + 8, rect['y'] + 26
        # Draw the moving glyphs independently of the unchanged rings and page.
        cv2.putText(before, f"Name{i}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (240,)*3, 1, cv2.LINE_AA)
        cv2.putText(after, f"Name{i}", (x, y + shift), cv2.FONT_HERSHEY_SIMPLEX, .55, (240,)*3, 1, cv2.LINE_AA)
    return geometry, before, after

class NameMotionTests(unittest.TestCase):
    def test_synthetic_name_corners_measure_zero_and_motion(self):
        page,image=synthetic_page()
        for dy in (0,-12,3):
            result=name_motion(image,np.roll(image,dy,axis=0),page['geometry'])
            self.assertTrue(result['reliable']);self.assertAlmostEqual(result['dy'],dy,delta=.3)
    def test_only_names_move_while_public_discs_stay(self):
        geometry,image,after=moving_names(-5)
        result=name_motion(image,after,geometry)
        self.assertTrue(result['reliable']);self.assertAlmostEqual(result['dy'],-5,delta=.3)
    def test_projected_bands_track_only_name_motion(self):
        geometry,image,after=moving_names(-5)
        tracker=NameStability(geometry);first=tracker.prepare(image)
        target=tracker.prepare(after,first)
        self.assertIsNotNone(first.name_points)
        result=glyph_motion(first,target)
        self.assertTrue(result['reliable']);self.assertAlmostEqual(result['dy'],-5,delta=.5)

    def test_no_name_evidence_is_not_stability_proof(self):
        page,image=synthetic_page()
        self.assertFalse(name_motion(image*0,image*0,page['geometry'])['reliable'])

class ForwardSettlingTests(unittest.TestCase):
    def settle(self,offsets,*,global_stable=False,prepare_delay=0,early_confirmation=False):
        owner,clock,image,motion,prepare,captures=owner_for(offsets)
        build=prepare.side_effect
        def prepared(im, previous=None, *, defer_names=False):
            if previous is None and prepare_delay:clock.sleep(prepare_delay)
            frame=build(im,previous)
            if global_stable:frame.compare=lambda _:dict(stable=True,ncc=1.,shift_px=[0.,0.],response=1.)
            return frame
        prepare.side_effect=prepared
        with patch.object(production,'time',clock),patch.object(production,'now_ms',lambda start:(clock.value-start)*1000),patch.object(production,'glyph_motion',motion),patch.object(production,'NameStability',return_value=SimpleNamespace(prepare=prepare, prepare_glyphs=Mock())):
            result=production.FullShadowSession.stabilize_forward(owner,image,'unit','main',100.,
                                                                  early_confirmation=early_confirmation)
        owner.ocr_backend.geometry.assert_not_called()
        self.assertEqual(prepare.call_count,1+len(captures))
        owner.motion_calls=motion.call_count
        return result,owner,clock,captures
    def test_two_comparisons_then_immediate_exit_without_full_window(self):
        result,owner,clock,captures=self.settle([0,0,0])
        self.assertEqual(len(captures),2);self.assertTrue(owner.current_forward_stability['complete'])
        self.assertLess(clock.value-100,.5)
        self.assertEqual(owner.motion_calls,3)
    def test_ordinary_page_can_advance_second_probe_without_dropping_the_third_frame(self):
        _,owner,clock,captures=self.settle([0,0],early_confirmation=True)
        self.assertEqual(len(captures),2)
        self.assertAlmostEqual(clock.sleeps[0],.2,places=3)
        self.assertAlmostEqual(captures[1][1]-captures[0][1],.15,places=3)
        self.assertEqual(owner.motion_calls,3)
        self.assertEqual(owner.current_forward_stability['early_confirmation_ms'],150)

    def test_failed_viewport_check_skips_optical_flow_and_keeps_the_standard_interval(self):
        _,owner,_,captures=self.settle([6,6,6],early_confirmation=True)
        self.assertEqual(len(captures),3)
        self.assertAlmostEqual(captures[1][1]-captures[0][1],.2,places=3)
        self.assertEqual(owner.motion_calls,3)
        self.assertFalse(owner.current_stability[0]['name_motion']['reliable'])
        self.assertNotIn('early_confirmation_ms',owner.current_forward_stability)

    def test_fast_second_probe_still_rejects_accumulated_drift(self):
        _,owner,_,captures=self.settle([1,2.5,2.5,2.5],global_stable=True,early_confirmation=True)
        self.assertAlmostEqual(captures[1][1]-captures[0][1],.15,places=3)
        self.assertAlmostEqual(captures[2][1]-captures[1][1],.2,places=3)
        self.assertEqual(owner.current_stability[1]['stable_span_px'],2.5)
        self.assertEqual(len(captures),3)

    def test_more_than_six_comparisons_can_succeed_within_time_bound(self):
        _,owner,clock,captures=self.settle([3,6,9,12,15,18,21,21,21])
        self.assertEqual(len(captures),9);self.assertLess(clock.value-100,production.FORWARD_SETTLE_MAX_S)
        self.assertTrue(owner.current_forward_stability['complete'])
    def test_tail_rebound_gets_more_checks_without_early_acceptance(self):
        _,owner,_,captures=self.settle([60,80,80,80])
        self.assertEqual(len(captures),4);self.assertEqual(owner.current_stability[-1]['direct_name_motion']['dy'],0)
    def test_public_disc_ncc_cannot_hide_name_motion(self):
        _,owner,_,captures=self.settle([4,8,8,8],global_stable=True)
        self.assertEqual(len(captures),4);self.assertTrue(all(x['stable'] for x in owner.current_stability))
        self.assertGreater(owner.current_stability[0]['name_motion']['dy'],2)
    def test_two_small_shifts_cannot_hide_cumulative_drift(self):
        _,owner,_,captures=self.settle([1.5,3,4.5,4.5,4.5],global_stable=True)
        self.assertEqual(len(captures),4)
        self.assertEqual(owner.current_stability[1]['stable_span_px'],3)
    def test_slow_initial_preparation_does_not_create_capture_burst(self):
        _,_,_,captures=self.settle([0,0],prepare_delay=.65)
        self.assertGreaterEqual(captures[1][1]-captures[0][1],.199)
    def test_timeout_retains_checks_and_never_returns_a_moving_frame(self):
        owner,clock,image,motion,prepare,captures=owner_for(list(range(3,150,3)))
        with patch.object(production,'time',clock),patch.object(production,'now_ms',lambda start:(clock.value-start)*1000),patch.object(production,'glyph_motion',motion),patch.object(production,'NameStability',return_value=SimpleNamespace(prepare=prepare, prepare_glyphs=Mock())):
            with self.assertRaisesRegex(RuntimeError,'before OCR'):
                production.FullShadowSession.stabilize_forward(owner,image,'unit','main',100.)
        self.assertFalse(owner.current_forward_stability['complete']);self.assertGreater(len(captures),6)
        self.assertLess(clock.value-100,production.FORWARD_SETTLE_MAX_S+.1)
        self.assertEqual(owner.current_forward_stability['window_ms'],production.FORWARD_SETTLE_MAX_S*1000)

class SwipeIntegrationTests(unittest.TestCase):
    def owner(self,directory):
        page,image=synthetic_page();clock=Clock();pipelines=[]
        detail=SimpleNamespace(status=SimpleNamespace(succeeded=True),nodes=[SimpleNamespace(action=SimpleNamespace(success=True,raw_detail={}))])
        owner=SimpleNamespace(check=lambda:None,section='main',out=Path(directory),events=[],check_backpack=lambda *args:None,
             capture=lambda label:image,current_stability=[],defer_capture_writes=nullcontext,
             context=SimpleNamespace(run_task=lambda node,pipeline:pipelines.append(pipeline) or detail))
        def legacy(im,*args):owner.current_stability=[{'stable':True},{'stable':True}];return im
        def forward(im,*args,**kwargs):owner.current_stability=[{'stable':True},{'stable':True}];owner.current_forward_stability={'complete':True};return im
        owner.stabilize=Mock(side_effect=legacy);owner.stabilize_forward=Mock(side_effect=forward)
        return owner,clock,pipelines,image
    def test_forward_uses_500_500_zero_fixed_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            owner,clock,pipelines,_=self.owner(directory)
            with patch.object(production,'time',clock),patch.object(production,'now_ms',lambda start:(clock.value-start)*1000):
                plan={'mode':'normal','target_rows':4,'touch_length_px':630,'swipe_begin':[360,1000],'swipe_end':[360,370]}
                _,event=production.FullShadowSession.swipe_capture(owner,{'swipes':0,'_deadline':200.},plan,'unit')
            params=pipelines[0]['StarSwipeEndHoldCalibrationNative']['action']['param']
            self.assertEqual((params['duration'],params['end_hold'],params['begin'],params['end']),(500,500,[360,1000,1,1],[360,370,1,1]))
            self.assertEqual(clock.sleeps,[]);self.assertEqual(event['wait_ms'],0.)
            owner.stabilize_forward.assert_called_once();owner.stabilize.assert_not_called()
    def test_only_ordinary_page_gets_early_confirmation(self):
        plan={'mode':'normal','target_rows':4,'touch_length_px':630,'swipe_begin':[360,1000],'swipe_end':[360,370]}
        for label,allowed in (('page-001',True),('page-001-retry',False),('bottom-probe',False),('bottom-confirmation',False)):
            with self.subTest(label=label),tempfile.TemporaryDirectory() as directory:
                owner,clock,_,_=self.owner(directory)
                with patch.object(production,'time',clock),patch.object(production,'now_ms',lambda start:(clock.value-start)*1000):
                    production.FullShadowSession.swipe_capture(owner,{'swipes':0,'_deadline':200.},plan,label)
                self.assertIs(owner.stabilize_forward.call_args.kwargs['early_confirmation'],allowed)

    def test_recovery_correction_and_confirmation_share_swipe_and_settling(self):
        for label,mode,rows,touch,begin,end in (
            ('reverse','recovery',2,332,397,729),
            ('known-overshoot','frontier_correction',0,62,388,450),
            ('known-undershoot','frontier_correction',0,246,1000,754),
            ('bottom-confirmation','normal',4,630,1000,370),
            ('page','bridge',1,167,1000,833),
        ):
            with self.subTest(label=label),tempfile.TemporaryDirectory() as directory:
                owner,clock,pipelines,_=self.owner(directory)
                plan={'mode':mode,'target_rows':rows,'touch_length_px':touch,'swipe_begin':[360,begin],'swipe_end':[360,end]}
                with patch.object(production,'time',clock),patch.object(production,'now_ms',lambda start:(clock.value-start)*1000):
                    _,event=production.FullShadowSession.swipe_capture(owner,{'swipes':0,'_deadline':200.},plan,label)
                self.assertEqual(event['target_rows'],rows)
                self.assertEqual(event['plan'],plan)
                node=pipelines[0]['StarSwipeEndHoldCalibrationNative'];params=node['action']['param']
                self.assertEqual((params['duration'],params['end_hold'],node['post_delay']),(500,500,0))
                self.assertEqual((params['begin'],params['end']),([360,begin,1,1],[360,end,1,1]))
                self.assertEqual(clock.sleeps,[]);self.assertEqual(event['wait_ms'],0.)
                owner.stabilize_forward.assert_called_once();owner.stabilize.assert_not_called()

    def test_failed_settling_is_diagnosed_without_ocr_or_merging(self):
        with tempfile.TemporaryDirectory() as directory:
            owner,clock,_,image=self.owner(directory)
            page,_=synthetic_page();owner.inventories={'main':PositionInventory('main')};owner.sections={};owner.progress=lambda *args:None
            owner.recognize=Mock(return_value=copy.deepcopy(page));owner.save_page=lambda *args:None
            owner.stabilize_forward.side_effect=RuntimeError('moving frame rejected before OCR')
            owner.swipe_capture=MethodType(production.FullShadowSession.swipe_capture,owner)
            with patch.object(production,'time',clock),patch.object(production,'now_ms',lambda start:(clock.value-start)*1000):
                with self.assertRaisesRegex(RuntimeError,'before OCR'):production.FullShadowSession.scan(owner,'main',image)
            self.assertEqual(owner.recognize.call_count,1) # Only the initial, already-stable page.
            self.assertEqual(len(owner.inventories['main'].items),16);self.assertFalse(owner.sections['main']['complete'])
            error=json.loads(next(Path(directory).glob('*stability-error.json')).read_text(encoding='utf-8'))
            self.assertFalse(error['settled']);self.assertIn('stability_checks',error)


class BackgroundCaptureTests(unittest.TestCase):
    def create_session(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        buffer = np.zeros((1280, 720, 3), dtype=np.uint8)
        job = SimpleNamespace(succeeded=True, get=lambda: buffer)
        context = SimpleNamespace(tasker=SimpleNamespace(
            stopping=False, controller=SimpleNamespace(post_screencap=lambda: SimpleNamespace(wait=lambda: job))))
        with patch.object(production, 'REPO', root), patch.object(production, 'PACKAGED_RUNTIME', root):
            session = production.FullShadowSession(context, {'shadow': True})
        self.addCleanup(session.capture_writer.shutdown)
        return session, buffer

    def test_capture_defers_encoding_then_archives_the_original_pixels(self):
        session, buffer = self.create_session()
        png_writer = session.save_capture_png
        threads = []
        def trace(name, image):
            threads.append(current_thread().name)
            return png_writer(name, image)
        with patch.object(session, 'save_capture_png', side_effect=trace):
            with session.defer_capture_writes():
                buffer[:] = 17
                first = session.capture('swipe')
                buffer[:] = 41
                last = session.capture('stable')
                self.assertEqual(threads, [])
                self.assertFalse(first.flags.writeable or last.flags.writeable)
                self.assertEqual(int(first[0,0,0]), 17)
            buffer[:] = 90
            page, _ = synthetic_page()
            page.update(status='accepted', capture=session.last_capture)
            session.save_page(page, production.time.perf_counter())
        for record, pixels in zip(session.captures, (first, last)):
            stored = production.cv2.imread(str(session.out / record['file']))
            self.assertTrue(np.array_equal(stored, pixels))
            self.assertEqual(record['pixel_sha256'], production.hash_image(stored))
            self.assertIsNotNone(record['png_save_ms'])
        self.assertTrue(all(thread.startswith('star-capture') for thread in threads))
        self.assertEqual(len(threads), 2)
        entry = json.loads((session.out/'pages'/f'{page["sourceImageId"]}.json').read_text(encoding='utf-8'))
        self.assertEqual(entry['capture'], session.last_capture)

    def test_failed_scan_flushes_other_frames_and_records_the_write_error(self):
        session, buffer = self.create_session()
        session.prepare = lambda: buffer
        png_writer = session.save_capture_png
        def fail_one(name, image):
            if name.endswith('-lost.png'):
                raise OSError('test capture write failure')
            return png_writer(name, image)
        def interrupted(*_):
            session.capture('lost')
            session.capture('retained')
            raise RuntimeError('test stability failure')
        with patch.object(session, 'stabilize', side_effect=interrupted), \
             patch.object(session, 'save_capture_png', side_effect=fail_one), \
             patch.object(production, 'NativeStarOcr'):
            self.assertFalse(session.execute())
        failure = json.loads((session.out/'error.json').read_text(encoding='utf-8'))
        self.assertEqual(failure['error'], 'test stability failure')
        self.assertEqual(failure['capture_write_error'], 'test capture write failure')
        self.assertIn('png_save_error', session.captures[0])
        self.assertTrue((session.out/session.captures[1]['file']).is_file())


if __name__ == "__main__":
    unittest.main()
