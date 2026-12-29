"""Keep a small diagnostic record when a star scan has finished."""
import json
import os
import re
import tempfile
from pathlib import Path

from utils import logger

SYNC_DIAGNOSTICS_RETENTION_VERSION = 1
_CAPTURE = re.compile(r'[0-9]+-[a-z0-9-]+\.png')
_PAGE = re.compile(r'(?:main|support)-[a-z0-9-]+\.json')
_TEMPORARY = (
    'progress.json', 'navigation.json', 'bag-results.json', 'experience-results.json',
    'tail-merge.json', 'main-results.json', 'support-results.json', 'timing.json',
    'completed-fields.jsonl', 'context-ocr.jsonl', 'position-recovery.json',
    'page-identity.json', 'pages/checkpoints.jsonl',
)
_SECTION_KEYS = (
    'complete', 'final_count', 'stop_reason', 'swipes', 'recovery_attempts', 'bottom_attempts',
    'terminal_row_offset',
)


def _owned_file(path):
    return path.resolve() == path and not path.is_symlink() and path.is_file()


def _read(path):
    if not _owned_file(path):
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def _last_evidence(directory, report, inventory, pages, captures):
    events = report.get('events', [])[-4:]
    # A scan may stop before the problem page can be recognized. Keep its last
    # observations and the last two checkpoints that precede it.
    bag = inventory.get('bag', {})
    kept_pages = pages[-2:]
    if 'bag_count_inventory_mismatch' in bag.get('warnings', []):
        # Compare the final checkpoint of each section with the game total.
        last_by_section = {page['file'].split('-', 1)[0]: page for page in pages}
        kept_pages = list(last_by_section.values())
    kept_names = {entry['file'] for entry in captures[-3:]}
    for page in kept_pages:
        try:
            record = _read(directory / 'pages' / page['file'])
        except (OSError, ValueError):
            continue  # An incomplete page file is itself evidence worth keeping.
        kept_names.add((record.get('capture') or {}).get('file'))
    experience = inventory.get('experience', {})
    if bag.get('warnings') or not experience.get('file'):
        kept_names.add(bag.get('file'))
    else:
        kept_names.add(experience['file'])
    return kept_pages, [entry for entry in captures if entry['file'] in kept_names], events


def compact_star_run(directory: Path, repo: Path, *, synced=False, stopped=False):
    """Compact a completed run after diagnostic upload has selected its evidence."""
    if (repo / 'debug' / 'keep-star-level-samples.flag').is_file():
        return
    try:
        _compact_star_run(directory, synced=synced, stopped=stopped)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        logger.warning('星石本地诊断文件清理未完成')


def _compact_star_run(directory, *, synced, stopped):
    report_path = directory / 'result.json'
    report = _read(report_path)
    if (report.get('diagnostics_retention_version') != SYNC_DIAGNOSTICS_RETENTION_VERSION
            or report.get('run_id') != directory.name
            or report.get('outcome') not in ('completed', 'failed_stop')):
        return
    inventory = _read(directory / 'inventory.json')
    if not inventory:
        return
    experience = inventory.get('experience', {})
    healthy = (inventory.get('complete') is True and experience.get('captured') is True
               and experience.get('complete') is True and not (directory / 'error.json').exists())
    keep_evidence = not healthy and not stopped
    captures = [entry for entry in report.get('captures', []) if _CAPTURE.fullmatch(entry['file'])]
    pages = [entry for entry in report.get('pages', []) if _PAGE.fullmatch(entry['file'])]
    remove = set(_TEMPORARY)
    remove.update(entry['file'] for entry in captures)
    remove.update('pages/' + entry['file'] for entry in pages)
    for event in report.get('events', []):
        section, swipe = event.get('section'), event.get('swipe')
        if section in ('main', 'support') and type(swipe) is int and 1 <= swipe <= 30:
            remove.add(f'{section}-swipe-{swipe:03d}-claim.json')
            remove.add(f'{section}-swipe-{swipe:03d}-stability-error.json')
    if synced:
        # Verified receipt exists and the pending pointer is already removed.
        remove.update(('inventory-sync.json', 'sync-binding.json'))
    sections = {
        name: {key: section[key] for key in _SECTION_KEYS if key in section}
        for name, section in report['sections'].items()
    }
    for name, section in report['sections'].items():
        if 'terminal_selection' in section:
            sections[name]['terminal_selection' if keep_evidence else 'terminal_row_offset'] = (
                section['terminal_selection'] if keep_evidence
                else section['terminal_selection']['selected_row_offset']
            )
    summary = dict(
        run_id=directory.name, outcome='synced' if synced else report['outcome'],
        complete=inventory.get('complete') is True, sections=sections,
        action_wall_ms=report['action_wall_ms'], diagnostics_pruned=True,
        diagnostics_retention_version=SYNC_DIAGNOSTICS_RETENTION_VERSION,
    )
    if 'scope' in inventory:
        summary['scope'] = inventory['scope']
        for name, section in sections.items():
            section['final_count'] = inventory['sections'][name]['count']
    if keep_evidence:
        kept_pages, kept_captures, events = _last_evidence(directory, report, inventory, pages, captures)
        summary.update(pages=kept_pages, captures=kept_captures, events=events)
        remove.difference_update(entry['file'] for entry in kept_captures)
        remove.difference_update('pages/' + entry['file'] for entry in kept_pages)
        if not experience.get('complete'):
            remove.discard('experience-results.json')
        if report['outcome'] == 'failed_stop':
            remove.difference_update(('navigation.json', 'tail-merge.json', 'position-recovery.json'))
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory,
                                     prefix='result-', suffix='.tmp', delete=False) as stream:
        pending = Path(stream.name)
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    try:
        for name in remove:
            path = directory / name
            if _owned_file(path):
                path.unlink()
        os.replace(pending, report_path)
    finally:
        pending.unlink(missing_ok=True)
