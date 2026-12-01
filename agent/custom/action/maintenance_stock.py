"""Read scoped V2 snapshots and persist individual sweep attempts."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
import re
from codecs import BOM_UTF8
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib import request

from custom.action.inventory_reporting import (
    ACCOUNT_ID_PATTERN,
    BoundAccount,
    MACHINE_MARKER,
    MAX_COUNT,
    REPORT_END,
    REPORT_START,
    UploadSettings,
    inventory_file_lock,
    resolve_inventory_report_destination,
)


@dataclass
class Stock:
    counts: dict[str, int] = field(default_factory=dict)
    baselines: dict[str, datetime] = field(default_factory=dict)
    receipts: set[str] = field(default_factory=set)
    user_id: str | None = None


@dataclass(frozen=True)
class ReportTarget:
    rewards: Path
    account: str | None
    device_scope: str | None = None


@dataclass
class Record:
    time: datetime
    id: str
    owner: str | None
    kind: str
    channel: str
    scope: str | None
    counts: dict[str, int]
    device_scope: str | None


def timestamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("库存时间无效")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("库存时间缺少时区")
    return result


def now() -> datetime:
    return datetime.now(timezone.utc)


def parse_item_block(path, block, names, reverse) -> Record:
    fields = dict(s.split("：", 1) for s in block if "：" in s and not s.startswith(" "))
    markers = [s[len(MACHINE_MARKER) :] for s in block if s.startswith(MACHINE_MARKER)]
    if len(markers) != 1:
        raise ValueError(f"{path.name} 缺少有效库存记录标记")
    ref = json.loads(markers[0])
    sections = [s for s in block if s in ("道具：", "密探：")]
    ids = ref["r"]
    if (
        not isinstance(ids, list)
        or not all(isinstance(i, str) and i for i in ids)
        or len(ids) != len(sections)
        or len(set(sections)) != len(sections)
    ):
        raise ValueError(f"{path.name} 库存记录分区不一致")
    counts = {}
    for s in block[block.index("道具：") + 1 :]:
        if not s.startswith("  "):
            break
        name, sep, amount = s.strip().rpartition(" × ")
        key = reverse.get(name, name)
        if not sep or not re.fullmatch(r"[0-9]+", amount) or key in counts:
            raise ValueError(f"{path.name} 道具数量格式无效")
        if key in names:
            count = int(amount)
            if count > MAX_COUNT:
                raise ValueError(f"{path.name} 道具数量超出范围")
            counts[key] = count
    owner = ref.get("a")
    if owner != fields.get("子账号ID") or (
        owner is not None and not ACCOUNT_ID_PATTERN.fullmatch(owner)
    ):
        raise ValueError(f"{path.name} 库存记录账号不一致")
    kind = fields["类型"]
    if (
        kind not in ("奖励增量", "库存快照")
        or (kind == "库存快照" and ref.get("s") not in ("listed", "full"))
        or (kind == "奖励增量" and ref.get("s") is not None)
    ):
        raise ValueError(f"{path.name} 库存记录类型或快照范围无效")
    return Record(
        timestamp(fields["时间"]),
        ids[sections.index("道具：")],
        owner,
        fields["类型"],
        fields["渠道"],
        ref.get("s"),
        counts,
        ref.get("d"),
    )


def report_records(path: Path, names: dict[str, str], *, record_id: str | None = None):
    """Read only complete item blocks written by append_inventory_report."""
    if not path.is_file():
        return
    reverse = {name: key for key, name in names.items()}
    block = None
    header = REPORT_START.encode()
    footer = REPORT_END.encode()
    item_section = "道具：".encode()
    requested = json.dumps(record_id).encode() if record_id else None
    marker = MACHINE_MARKER.encode()
    with path.open("rb") as stream:
        for index, raw in enumerate(stream):
            line = raw.rstrip(b"\r\n")
            if index == 0:
                line = line.removeprefix(BOM_UTF8)
            if line == header:
                block = []
            elif line == footer and block is not None:
                if item_section in block and (
                    requested is None
                    or any(line.startswith(marker) and requested in line for line in block)
                ):
                    row = parse_item_block(
                        path, [line.decode("utf-8") for line in block], names, reverse
                    )
                    if record_id is None or row.id == record_id:
                        yield row
                block = None
            elif block is not None:
                block.append(line)


def local_stock(
    root: Path,
    settings: UploadSettings,
    names: dict[str, str],
    target: ReportTarget,
    *,
    since: datetime | None = None,
) -> Stock:
    profile_paths = {target.rewards}
    if settings.report_filename:
        profile_paths.update(
            resolve_inventory_report_destination(
                None, settings.report_filename, root, filename_prefix=prefix
            )
            for prefix in ("StockReport", "DailyRewards")
        )
    scoped_paths = profile_paths.copy()
    if not settings.report_filename:
        scoped_paths.update(root / f"{prefix}.txt" for prefix in ("StockReport", "DailyRewards"))
    paths = scoped_paths.copy()
    if target.account:
        paths.update(
            p
            for p in target.rewards.parent.glob("*.txt")
            if re.fullmatch(r"(?:StockReport|DailyRewards)(?:-.+)?", p.stem)
        )
    records = {}
    for path in sorted(paths):
        for row in report_records(path, names):
            if row.owner:
                matches = row.owner == target.account and path.parent == target.rewards.parent
            elif row.device_scope:
                matches = row.device_scope == target.device_scope and path in scoped_paths
            else:
                matches = not settings.token and target.account is None and path in profile_paths
            if not matches or (since is not None and row.time < since):
                continue
            prior = records.setdefault(row.id, row)
            if prior != row:
                raise ValueError("本地报告中同一记录 ID 的内容冲突")
    stock = Stock()
    for row in sorted(records.values(), key=lambda r: (r.time, r.kind == "库存快照")):
        stock.receipts.add(row.id)
        if row.kind == "库存快照":
            values = dict.fromkeys(names, 0) | row.counts if row.scope == "full" else row.counts
            stock.counts.update(values)
            stock.baselines.update(dict.fromkeys(values, row.time))
        elif row.kind == "奖励增量":
            for key, count in row.counts.items():
                if key in stock.counts:
                    stock.counts[key] += count
                    if stock.counts[key] > MAX_COUNT:
                        raise ValueError("本地库存数量超出允许范围")
    return stock


def cloud_stock(account_id: str, settings: UploadSettings, names: dict[str, str]) -> Stock:
    req = request.Request(
        settings.base_url + "/open-api/inventory/current?entity_type=item",
        headers={
            "Authorization": f"Bearer {settings.token}",
            "Accept": "application/json",
        },
    )
    with request.urlopen(req, timeout=10) as response:
        payload = json.load(response)
    if (
        not isinstance(payload, dict)
        or payload.get("status_code", payload.get("statusCode")) != 200
        or not isinstance(payload.get("data"), list)
    ):
        raise ValueError("YuanHub 库存响应无效")
    stock = Stock()
    rows = payload["data"]
    if not rows:
        return stock
    if (
        len(rows) != 1
        or not isinstance(rows[0], dict)
        or rows[0].get("entity_type") != "item"
        or rows[0].get("account_id") != account_id
    ):
        raise ValueError("YuanHub 返回的库存与连接码绑定账号不一致")
    row = rows[0]
    if isinstance(row.get("user_id"), str) and row["user_id"]:
        stock.user_id = row["user_id"]
    if not isinstance(row.get("entries"), dict):
        raise ValueError("YuanHub 缺少库存条目")
    full = timestamp(row["full_baseline_at"]) if row.get("full_baseline_at") else None
    for key in names:
        item = row["entries"].get(key, {"count": 0})
        if not isinstance(item, dict):
            continue
        try:
            listed = (
                timestamp(item["listed_baseline_at"]) if item.get("listed_baseline_at") else None
            )
        except ValueError:
            continue
        dates = [date for date in (full, listed) if date]
        if dates:
            count = item.get("count")
            if type(count) is not int or not 0 <= count <= MAX_COUNT:
                continue
            stock.counts[key] = count
            stock.baselines[key] = max(dates)
    return stock


def maintenance_lock(directory: Path, key: str):
    directory.mkdir(parents=True, exist_ok=True)
    return inventory_file_lock(
        directory / (hashlib.sha256(key.encode()).hexdigest() + ".lock"),
        busy="此账号已有库存保持任务正在执行",
    )


class SweepHistory:
    """Keep click evidence across runs. TXT files remain the source of local inventory."""

    def __init__(self, directory, device, settings):
        directory.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.service = settings.base_url
        self.code = settings.connection_key if settings.token else None
        self.scope = self.code
        if not self.scope:
            report = resolve_inventory_report_destination(None, settings.report_filename, directory)
            self.scope = "file:" + os.path.normcase(report.name)
        self.account = self.owner = None
        self.db = sqlite3.connect(directory / "history.sqlite3", timeout=10)
        if not self.db.execute("PRAGMA user_version").fetchone()[0]:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                if not self.db.execute("PRAGMA user_version").fetchone()[0]:
                    self.db.execute("""CREATE TABLE bindings (device, code, account, name, owner,
                                       seen, PRIMARY KEY (device, code))""")
                    self.db.execute("""CREATE TABLE evidence (id, item, device, code, account, owner,
                                       started, ended, baseline, confirmed DEFAULT 0)""")
                    # Preview builds used several incompatible JSON journals. Keep their files
                    # for manual import and require a snapshot taken after this upgrade.
                    if any(
                        re.fullmatch(r"(?:batches-|checks-)?[a-f0-9]{64}", p.stem)
                        for p in directory.rglob("*.json")
                    ):
                        self.db.execute(
                            "INSERT INTO evidence (ended) VALUES (?)", (now().isoformat(),)
                        )
                    self.db.execute("PRAGMA user_version=1")

    def close(self):
        self.db.close()

    def cached_account(self):
        row = self.db.execute(
            "SELECT account, name FROM bindings WHERE device=? AND code=?", (self.device, self.code)
        ).fetchone()
        return BoundAccount(*row) if row else None

    def bind(self, account, user_id=None):
        self.account = f"{self.service}\0{account.id}"
        with self.db:
            if user_id:
                self.db.execute(
                    "UPDATE evidence SET owner=? WHERE code=? AND account=? AND owner IS NULL",
                    (user_id, self.code, self.account),
                )
            prior = self.db.execute(
                "SELECT owner FROM bindings WHERE code=? AND account=? AND owner IS NOT NULL LIMIT 1",
                (self.code, account.id),
            ).fetchone()
            self.owner = user_id or (prior[0] if prior else None)
            self.db.execute(
                "INSERT OR REPLACE INTO bindings VALUES (?,?,?,?,?,?)",
                (self.device, self.code, account.id, account.name, self.owner, now().isoformat()),
            )

    @property
    def local_since(self):
        (value,) = self.db.execute(
            "SELECT MAX(seen) FROM bindings WHERE device=?", (self.device,)
        ).fetchone()
        return timestamp(value) if value else None

    def begin(self, items, cloud_baselines):
        invocation = uuid.uuid4().hex
        start = now()
        effective = start.isoformat(timespec="milliseconds")  # Same time as the V2 reward record.
        rows = (
            (
                invocation,
                item,
                self.device,
                self.scope,
                self.account,
                self.owner,
                effective,
                cloud_baselines[item].isoformat() if item in cloud_baselines else None,
            )
            for item in items
        )
        with self.db:
            self.db.executemany(
                """INSERT INTO evidence (id,item,device,code,account,owner,started,baseline)
                                   VALUES (?,?,?,?,?,?,?,?)""",
                rows,
            )
        return invocation, start

    def finish(self, invocation, *, rejected=False, ended_at=None, confirmed=False):
        with self.db:
            if rejected:
                self.db.execute("DELETE FROM evidence WHERE id=?", (invocation,))
            else:
                self.db.execute(
                    "UPDATE evidence SET ended=?, confirmed=? WHERE id=? AND ended IS NULL",
                    ((ended_at or now()).isoformat(), confirmed, invocation),
                )

    def observe(self, scanned, cloud_counts):
        if not self.account:
            return
        rows = (
            (
                item,
                self.device,
                self.code,
                self.account,
                self.owner,
                scanned.baselines[item].isoformat(),
            )
            for item, count in scanned.counts.items()
            if cloud_counts.get(item) != count
        )
        with self.db:
            self.db.executemany(
                """INSERT INTO evidence (item,device,code,account,owner,ended)
                                   VALUES (?,?,?,?,?,?)""",
                rows,
            )

    def mask(self, stock, *, cloud):
        rows = self.db.execute(
            """SELECT id,item,device,code,account,owner,started,ended,baseline,confirmed
                                  FROM evidence WHERE device=? OR account=? OR code=? OR device IS NULL""",
            (self.device, self.account, self.code),
        ).fetchall()
        recovered_at = now().isoformat()
        with self.db:
            for invocation, item, device, code, account, owner, start, end, original, ack in rows:
                if item is None:  # One-time upgrade from preview journals of unknown ownership.
                    for key, clock in stock.baselines.items():
                        if clock <= timestamp(end):
                            stock.counts.pop(key, None)
                    continue
                same_code = self.code is not None and code == self.code
                trusted = (
                    account
                    and account == self.account
                    and (same_code or (owner and owner == self.owner))
                )
                other_account = account and self.account and account != self.account
                other_user = owner and self.owner and owner != self.owner
                if (
                    other_account
                    or other_user
                    or (device != self.device and not (trusted or same_code))
                ):
                    continue
                # On one device a user may keep separate local files or separate unverified codes.
                if (
                    not account
                    and not self.account
                    and code
                    and code != self.scope
                    and code.startswith("file:") == self.scope.startswith("file:")
                ):
                    continue
                if end is None:  # The run lock has been reacquired after a hard interruption.
                    end = recovered_at
                    self.db.execute(
                        "UPDATE evidence SET ended=? WHERE id=? AND ended IS NULL",
                        (end, invocation),
                    )
                clock = stock.baselines.get(item)
                if clock is None:
                    continue
                if start is None:  # A local scan disagreed with this cloud snapshot.
                    if cloud and clock < timestamp(end):
                        stock.counts.pop(item, None)
                    continue
                if clock > timestamp(end):
                    continue
                local_receipt = not cloud and f"myshare:{invocation}" in stock.receipts
                cloud_receipt = cloud and trusted and ack and original == clock.isoformat()
                if not ((local_receipt or cloud_receipt) and clock < timestamp(start)):
                    stock.counts.pop(item, None)
