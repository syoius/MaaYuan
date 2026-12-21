"""Read one account's inventory. Only the latest sweep affecting each item matters."""

from __future__ import annotations

import json
import time
from codecs import BOM_UTF8
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from urllib import request

from custom.action.inventory_reporting import (
    ACCOUNT_ID_PATTERN,
    MACHINE_MARKER,
    MAX_COUNT,
    REPORT_END,
    REPORT_START,
    inventory_file_lock,
    resolve_inventory_report_destination,
)


@dataclass
class Stock:
    counts: dict[str, int] = field(default_factory=dict)
    baselines: dict[str, float] = field(default_factory=dict)
    receipts: set[tuple[str, str]] = field(default_factory=set)
    user_id: str | None = None


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("库存时间无效")
    date = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if date.tzinfo is None:
        raise ValueError("库存时间缺少时区")
    return date.timestamp()


def report_records(path, names, device, connection, named):
    """Only complete, matching V2 item blocks can contribute to the balance."""
    if not path.is_file():
        return
    reverse = {name: key for key, name in names.items()}
    block = None
    with path.open("rb") as file:
        for raw in file:
            line = raw.removeprefix(BOM_UTF8).rstrip(b"\r\n")
            if line == REPORT_START.encode():
                block = []
            elif block is not None and line == REPORT_END.encode():
                if "道具：".encode() in block:
                    yield from parse_items(
                        [s.decode() for s in block], names, reverse, device, connection, named
                    )
                block = None
            elif block is not None:
                block.append(line)


def parse_items(block, names, reverse, device, connection, named):
    markers = [s.removeprefix(MACHINE_MARKER) for s in block if s.startswith(MACHINE_MARKER)]
    if len(markers) != 1:
        raise ValueError("本地报告缺少有效库存记录标记")
    ref = json.loads(markers[0])
    if not isinstance(ref, dict):
        raise ValueError("库存标记无效")
    owner, scope = ref.get("a"), ref.get("d")
    if owner:
        if not connection or scope != connection:
            return
    elif scope != device and not (named and not connection and scope is None):
        return
    fields = dict(s.split("：", 1) for s in block if "：" in s and not s.startswith(" "))
    if owner != fields.get("子账号ID") or (owner and not ACCOUNT_ID_PATTERN.fullmatch(owner)):
        raise ValueError("库存记录账号不一致")
    sections = [s for s in block if s in ("道具：", "密探：")]
    ids = ref["r"]
    if (
        not isinstance(ids, list)
        or not all(isinstance(i, str) and i for i in ids)
        or len(ids) != len(sections)
        or len(set(sections)) != len(sections)
    ):
        raise ValueError("库存记录分区不一致")
    kind, snapshot = fields["类型"], ref.get("s")
    if (kind, snapshot) not in (("库存快照", "listed"), ("库存快照", "full"), ("奖励增量", None)):
        raise ValueError("库存记录类型或快照范围无效")
    counts = {}
    for line in block[block.index("道具：") + 1 :]:
        if not line.startswith("  "):
            break
        name, sep, amount = line.strip().rpartition(" × ")
        key = reverse.get(name, name)
        if (
            not sep
            or not amount.isascii()
            or not amount.isdecimal()
            or key in counts
            or int(amount) > MAX_COUNT
        ):
            raise ValueError("道具数量无效")
        if key in names:
            counts[key] = int(amount)
    if snapshot == "full":
        counts = dict.fromkeys(names, 0) | counts
    yield ids[sections.index("道具：")], (timestamp(fields["时间"]), snapshot, counts)


def local_stock(root, settings, names, device):
    profile = settings.report_filename
    paths = {
        resolve_inventory_report_destination(f"{prefix}.txt", profile, root, filename_prefix=prefix)
        for prefix in ("StockReport", "DailyRewards")
    }
    connection = settings.connection_key if settings.token else None
    records = {}
    # Bound reports keep their normal filename, including after an account rename.
    for path in paths | (set(root.glob("DailyRewards-*.txt")) if connection and not profile else set()):
        for ref, row in report_records(
            path, names, device if path in paths else "", connection, bool(profile)
        ):
            if records.setdefault(ref, row) != row:
                raise ValueError("本地报告中同一记录 ID 的内容冲突")
    stock = Stock()
    for ref, (clock, snapshot, counts) in sorted(records.items(), key=lambda r: (r[1][0], bool(r[1][1]))):
        if snapshot:
            stock.counts.update(counts)
            stock.baselines.update(dict.fromkeys(counts, clock))
        else:
            for key, count in counts.items():
                if key in stock.counts:
                    stock.counts[key] += count
                    stock.receipts.add((ref, key))
                    if stock.counts[key] > MAX_COUNT:
                        raise ValueError("本地库存数量超出允许范围")
    return stock


def cloud_stock(account, settings, names):
    req = request.Request(
        settings.base_url + "/open-api/inventory/current?entity_type=item",
        headers={"Authorization": f"Bearer {settings.token}", "Accept": "application/json"},
    )
    with request.urlopen(req, timeout=10) as response:
        payload = json.load(response)
    if not isinstance(payload, dict) or payload.get("status_code", payload.get("statusCode")) != 200:
        raise ValueError("YuanHub 库存响应无效")
    rows = payload.get("data")
    if rows == []:
        return Stock()
    if (
        not isinstance(rows, list)
        or len(rows) != 1
        or not isinstance(rows[0], dict)
        or rows[0].get("entity_type") != "item"
        or rows[0].get("account_id") != account
    ):
        raise ValueError("YuanHub 返回的库存与连接码绑定账号不一致")
    row = rows[0]
    if not isinstance(row.get("entries"), dict):
        raise ValueError("YuanHub 缺少库存条目")
    user = row.get("user_id")
    stock = Stock(user_id=user if isinstance(user, str) else None)
    full = timestamp(row["full_baseline_at"]) if row.get("full_baseline_at") else None
    for key in names:
        item = row["entries"].get(key, {"count": 0})
        if not isinstance(item, dict):
            continue
        count = item.get("count")
        try:
            listed = timestamp(item["listed_baseline_at"]) if item.get("listed_baseline_at") else None
        except ValueError:
            continue
        dates = [d for d in (full, listed) if d is not None]
        if dates and type(count) is int and 0 <= count <= MAX_COUNT:
            stock.counts[key] = count
            stock.baselines[key] = max(dates)
    return stock


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stock_keys(settings, device, account, user):
    # Explicitly named offline profiles are independent, even on the same emulator.
    profile = (settings.report_filename or "").casefold()
    keys = {"device": digest([device, profile])}
    if settings.token:
        keys["connection"] = settings.connection_key
        if account and user:
            keys["account"] = digest([settings.base_url, user, account])
    return keys


@contextmanager
def checks(root: Path, state):
    """Compare and replace under a short lock. Never hold a file across Pipeline callbacks."""
    folder = root / "data/inventory-maintenance"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "checks.json"
    with inventory_file_lock(folder / "checks.lock"):
        data = json.loads(path.read_text("utf-8")) if path.exists() else {}
        scopes = [data.setdefault(key, {}) for key in sorted(state["keys"].values())]
        before = digest(scopes)
        if state.get("stamp", before) != before:
            raise RuntimeError("其他库存任务已更新该账号，请重新读取库存")
        yield scopes
        state["stamp"] = digest(scopes)
        if state["stamp"] != before:
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(data), encoding="utf-8")
            temp.replace(path)


def reconcile(root, state, stock, cloud):
    # Never try to replay a former preview's journal.
    legacy = root / "data/inventory-maintenance/history.sqlite3"
    if legacy.exists():
        cutoff = legacy.stat().st_mtime
        for key, clock in stock.baselines.items():
            if clock <= cutoff:
                stock.counts.pop(key, None)
    with checks(root, state) as scopes:
        for scope in scopes:
            for key, marker in scope.items():
                account = state["keys"].get("account")
                if account and marker.get("account", account) != account:
                    continue
                if not marker.get("end"):
                    marker["end"] = time.time()  # hard stop between clicking and reporting
                clock = stock.baselines.get(key)
                if clock is None or clock > marker["end"]:
                    continue
                if marker["end"] >= state.get("read_at", float("inf")):
                    stock.counts.pop(key, None)
                    continue
                if cloud:
                    if marker.get("cloud") == clock and marker.get("owner") in state["keys"].values():
                        continue
                elif clock == marker.get("scan") or (
                    clock == marker.get("local") and (marker.get("receipt"), key) in stock.receipts
                ):
                    continue
                stock.counts.pop(key, None)
    # An acknowledgement only applies to the inventory snapshot that informed this plan.
    state["local"] = {k: stock.baselines[k] for k in stock.counts}
    state["baselines"] = state["local"].copy() if cloud else {}


def marker_for(state, **values):
    if account := state["keys"].get("account"):
        values["account"] = account
    return values


def mark_scan(root, state, scanned, at):
    state["local"].update(dict.fromkeys(scanned, at))
    changed = {k for k, v in scanned.items() if state["counts"].get(k) != v}
    if changed:
        with checks(root, state) as scopes:
            for key in changed:
                state["baselines"].pop(key, None)
                for scope in scopes:
                    scope[key] = marker_for(state, end=at, scan=at)


def mark_submission(root, state, batch, items):
    with checks(root, state) as scopes:
        state["previous"] = [{k: scope.get(k) for k in items} for scope in scopes]
        for scope in scopes:
            for key in items:
                scope[key] = marker_for(state, start=timestamp(batch["started"]))


def finish_submission(root, state, *, rejected=False, settled=False, uploaded=False):
    with checks(root, state) as scopes:
        for scope, old in zip(scopes, state.pop("previous"), strict=True):
            for key, prior in old.items():
                if rejected:
                    if prior:
                        scope[key] = prior
                    else:
                        scope.pop(key)
                    continue
                marker = scope[key]
                marker["end"] = time.time()
                if settled:
                    marker["receipt"] = "myshare:" + state["batch"]["id"]
                    marker["local"] = state["local"].get(key)
                if uploaded:
                    marker["owner"] = state["keys"].get("account") or state["keys"]["connection"]
                    marker["cloud"] = state["baselines"].get(key)
                else:
                    # A later successful batch cannot vouch for an earlier missing upload.
                    state["baselines"].pop(key, None)
