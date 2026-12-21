"""Select one batch at a time; the existing Pipeline runs the bag and training tasks."""

from __future__ import annotations

import time
import uuid
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from urllib.error import HTTPError

from custom.action import maintenance_stock as inventory
from custom.action.fixed_reward_reporting import _item_names, parse_fixed_reward_plan
from custom.action.inventory_reporting import (
    AUTH_NODE_NAME,
    AUTO_UPLOAD_MODE,
    LOCAL_ONLY_MODE,
    TOKEN_REQUIRED_HINT,
    get_bound_account,
    read_upload_settings,
    report_device_scope,
)
from custom.action.maintenance_training import BOOK_XP, CONFIG, book_experience, load_goals
from custom.action.paged_item_recognition import _parse_params
from custom.reco.agent_item import REPO_ROOT
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from utils import logger

ENTRY = "库存保持启动"
SCAN = "背包识别-已在养成页-道具"
PREPARE = "库存保持-准备提交"
START = "点击开始历练扫荡"
CHECK = "历练扫荡-读取实际次数"
COUNTER = "历练扫荡-实际次数"
RED = "历练扫荡-检测行动力是否充足"
BEGIN = "库存保持-本批开始"
END = "库存保持-结束"
GROUP_LIMIT = 6


def log(message):
    logger.info(f"【库存保持】{message}")


def read_stock(context, root, config, names):
    read_at = time.time()
    mode = config["stock_source"]
    if mode not in ("local_report", "yuanhub") or type(config["scan_if_missing"]) is not bool:
        raise ValueError("库存来源或背包识别配置无效")
    settings = read_upload_settings(context, resolve_connection=False)
    device = report_device_scope(context)
    if not device:
        raise ValueError("无法确认当前设备，不能核对库存")
    cloud = mode == "yuanhub"
    account, stock = None, inventory.Stock()
    try:
        if not cloud:
            stock = inventory.local_stock(root, settings, names, report_device_scope(context, settings))
        elif not settings.token:
            log(TOKEN_REQUIRED_HINT)
        else:
            account = get_bound_account(replace(settings, mode=AUTO_UPLOAD_MODE)).id
            stock = inventory.cloud_stock(account, settings, names)
    except HTTPError as exc:
        log("连接码缺少查看当前库存权限" if exc.code == 403 else f"读取库存失败，HTTP {exc.code}")
    except (ValueError, TypeError, KeyError) as exc:
        if cloud:  # A mismatched account or malformed response must not authorize a fallback upload.
            raise
        log(f"读取本地库存失败：{exc}")
    except (OSError, RuntimeError) as exc:
        log(f"读取库存失败：{exc}")
    state = {
        "keys": inventory.stock_keys(settings, device, account, stock.user_id),
        "read_at": read_at,
        "account": account,
        "counts": stock.counts,
        "runs": {},
        "skip": [],
        "locked": {},
        "button": context.get_node_data(START)["recognition"],
        "levels": {k: context.get_node_data(f"找到{k}历练具体层数")["recognition"] for k in ("修为", "经验")},
    }
    before = set(stock.counts)
    inventory.reconcile(root, state, stock, cloud)
    log("库存来源：" + ("YuanHub 云库存" if cloud else "本地库存报告"))
    if lost := before - stock.counts.keys():
        log("、".join(names[key] for key in sorted(lost)) + "需要新盘点核对")
    return state


def plan_override(goal, stage, wanted, state):
    patch = deepcopy(stage.override)
    # A previous stage can be a template. Restore the original locale's OCR ROI and replacements.
    node = f"找到{goal.kind}历练具体层数"
    reco = patch[node]["recognition"]
    original = state["levels"][goal.kind]
    if reco.get("type", "OCR") == "OCR":
        patch[node]["recognition"] = {"type": "OCR", "param": original["param"] | reco["param"]}
    else:
        reco["param"]["roi"] = original["param"]["roi"]
    patch[CONFIG]["attach"]["sweep_count"] = 0
    patch[AUTH_NODE_NAME] = {"attach": {"mode": AUTO_UPLOAD_MODE if state["account"] else LOCAL_ONLY_MODE}}
    patch["库存保持-超过计划"] = {
        "recognition": {"param": {"expected": f"^(?:[{wanted + 1}-9]|[1-9][0-9]+)$"}}
    }
    patch[CHECK] = {
        "next": [
            "库存保持-超过计划",
            "库存保持-一次也不足",
            RED,
            *(f"{COUNTER}{n}" for n in range(wanted, 0, -1)),
        ]
    }
    patch[BEGIN] = {"next": [f"刷{goal.kind}历练启动"]}
    return patch


def decide(context, root, config, state):
    goals = load_goals(root, config)
    if not goals:
        log("未勾选目标，本轮扫荡 0 次")
        return {"next": [END]}, {}
    catalog = _item_names(root / "agent/items.json")
    names = {k: catalog[k] for goal in goals for k in (goal.targets or BOOK_XP)}
    if not state:
        if not any(node["name"] == PREPARE for node in context.get_node_data(COUNTER + "1")["next"]):
            raise ValueError("未加载库存保持的任务覆盖，已停止")
        state.update(read_stock(context, root, config, names))
        if config["scan_if_missing"] and any(g.gaps(state["counts"]) is None for g in goals):
            state["scanning"] = True
            params = _parse_params(context.get_node_data(SCAN)["action"]["param"]["custom_action_param"])
            return {"next": ["背包识别-start"]}, {
                AUTH_NODE_NAME: {"attach": {"mode": LOCAL_ONLY_MODE}},
                SCAN: {"action": {"param": {"custom_action_param": {**params, "snapshot_node": ENTRY}}}},
            }
    if state.pop("scanning", False):
        snapshot = {k: v for k, v in config.get("snapshot", {}).items() if k in names}
        if snapshot:
            inventory.mark_scan(root, state, snapshot, inventory.timestamp(config["snapshot_at"]))
            state["counts"].update(snapshot)
            log(f"本次养成背包盘点确认 {len(snapshot)} 项")
        else:
            log("背包盘点失败，未确认的目标跳过")
    counts = state["counts"]
    for goal in goals:
        label = goal.label
        if label in state["skip"]:
            continue
        runs = state["runs"].get(label, 0)
        if goal.experience:
            books = "、".join(f"{names[k]} {counts.get(k, '未知')}" for k in BOOK_XP)
            log(f"{label}库存：{books}，已确认经验 {book_experience(counts)}/{goal.experience}")
        else:
            amounts = "、".join(f"{names[k]} {counts.get(k, '未知')}/{v}" for k, v in goal.targets.items())
            log(f"{label}库存（当前/目标）：{amounts}")
        gaps = goal.gaps(counts)
        if not gaps:
            reason = "库存未知，跳过" if gaps is None else "已达标，还需 0 次"
            log(f"{label}{reason}，本轮已刷 {runs} 次")
            if gaps is None:
                state.setdefault("unknown", []).append(label)
            state["skip"].append(label)
            continue
        missing = "、".join(f"{names.get(k, k)} {n}" for k, n in gaps.items())
        plan = goal.plan_batches(gaps, set(state["locked"].get(label, ())))
        need = sum(n for _, n in plan)
        if state.get("exhausted") or runs >= GROUP_LIMIT or not plan:
            log(f"{label}已刷 {runs} 次，还缺{missing}，" + (f"预计还需 {need} 次" if plan else "无可扫关卡"))
            state["skip"].append(label)
            continue
        stage, n = plan[0]
        wanted = min(n, GROUP_LIMIT - runs)
        state.update(label=label, stage=stage.name, wanted=wanted)
        patch = plan_override(goal, stage, wanted, state)
        desc = f"第{stage.name}层" if not goal.experience else stage.name
        msg = f"{label}还缺{missing}，预计还需 {need} 次，本批计划{desc} {wanted} 次"
        log(msg)
        patch[BEGIN]["focus"] = msg
        return {"next": [BEGIN]}, patch
    summary = f"库存保持结束，本轮已刷 {sum(state['runs'].values())} 次"
    if state.get("unknown"):
        summary += f"。{'、'.join(state['unknown'])}库存未知，请先识别背包"
    return {"next": [END]}, {END: {"focus": summary}}


def reserve(context, root, state):
    settings = read_upload_settings(context, resolve_connection=False)
    keys = inventory.stock_keys(settings, report_device_scope(context), None, None)
    expected = {k: v for k, v in state["keys"].items() if k != "account"}
    if keys != expected or (settings.mode == AUTO_UPLOAD_MODE) != bool(state["account"]):
        raise ValueError("设备或连接码已变化，停止本次扫荡")
    config = context.get_node_data(CONFIG)["attach"]
    plan = parse_fixed_reward_plan(config)
    if state.get("batch") or plan.sweep_count > state["wanted"]:
        raise ValueError("扫荡次数与本批计划不符")
    batch = {
        "id": uuid.uuid4().hex,
        "account": state["account"],
        "source": settings.connection_key,
        "started": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
    }
    state["batch"] = batch
    inventory.mark_submission(root, state, batch, dict(plan.rewards))
    # Check the button and the selected count again on the very frame used to click.
    count = context.get_node_data(COUNTER + str(plan.sweep_count))["recognition"]
    return {
        CONFIG: {"attach": {"maintenance_batch": batch}},
        START: {
            "recognition": {
                "type": "And",
                "param": {
                    "all_of": [{"recognition": state["button"]}, {"recognition": count}],
                },
            }
        },
    }


def outcome(context, root, state, node):
    label = state["label"]
    if node == "库存保持-已结算":
        config = context.get_node_data(CONFIG)["attach"]
        plan = parse_fixed_reward_plan(config)
        uploaded = config.get("uploaded_batch") == state["batch"]["id"]
        inventory.finish_submission(root, state, settled=True, uploaded=uploaded)
        for key, amount in plan.rewards:
            state["counts"][key] += amount * plan.sweep_count
        state["runs"][label] = state["runs"].get(label, 0) + plan.sweep_count
        msg = f"{label}计划 {state['wanted']} 次，选中 {plan.sweep_count} 次并已见结算，本轮已刷 {state['runs'][label]} 次"
        if plan.sweep_count < state["wanted"] and context.get_hit_count(RED):
            state["exhausted"] = True
            msg += "，剩余体力不足"
    elif node == "库存保持-结算未确认":
        if state.get("batch"):
            inventory.finish_submission(root, state)
        raise RuntimeError("扫荡结算或记账未确认，停止重试，需用新盘点核对")
    else:
        if state.get("batch"):
            inventory.finish_submission(root, state, rejected=True)
        reason = node.removeprefix("库存保持-")
        if node == "库存保持-关卡不可扫":
            state["locked"].setdefault(label, []).append(state["stage"])
        elif node == "库存保持-体力不足":
            state["exhausted"] = True
        else:
            state["skip"].append(label)
        msg = f"{label} {state['stage']} {reason}，本轮已刷 {state['runs'].get(label, 0)} 次"
    state["batch"] = None
    log(msg)
    return {"库存保持-返回": {"focus": msg}}


@AgentServer.custom_action("InventoryMaintenance")
class InventoryMaintenance(CustomAction):
    def run(self, context, argv):
        try:
            config = context.get_node_data(ENTRY)["attach"]
            state = config.get("run", {})
            entry = {}
            if argv.node_name == ENTRY:
                entry, patch = decide(context, REPO_ROOT, config, state)
            elif argv.node_name == PREPARE:
                patch = reserve(context, REPO_ROOT, state)
            else:
                patch = outcome(context, REPO_ROOT, state, argv.node_name)
            patch[ENTRY] = {**entry, "attach": {"run": state}}
            if not context.override_pipeline(patch):
                raise RuntimeError("设置库存保持下一步失败")
            return CustomAction.RunResult(success=True)
        except (ValueError, RuntimeError, OSError) as exc:
            logger.error(f"库存保持已停止：{exc}")
            return CustomAction.RunResult(success=False)
        except Exception:
            logger.exception("库存保持已停止")
            return CustomAction.RunResult(success=False)
