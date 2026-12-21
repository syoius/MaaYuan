"""Use inventory records to choose the next training batch. Pipeline handles the UI."""

import json
from functools import lru_cache
from math import ceil

from custom.action import inventory_reporting as inventory
from custom.action.experience_book_stock_reporting import EXPERIENCE_BOOK_SNAPSHOT
from custom.action.fixed_reward_reporting import DEFAULT_CONFIG_NODE as CONFIG
from custom.action.fixed_reward_reporting import _item_names, parse_fixed_reward_plan
from custom.reco.agent_item import REPO_ROOT
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from utils import logger

ENTRY, BEGIN, END = "库存保持启动", "库存保持-本批开始", "库存保持-结束"
PREPARE, START = "库存保持-准备提交", "点击开始历练扫荡"
COUNTER, RED = "历练扫荡-实际次数", "历练扫荡-检测行动力是否充足"
GROUPS = {"wind_fire": "风火历练", "earth_water": "地水历练", "yin_yang": "阴阳历练", "experience": "经验历练"}
SET_COST = (180, 570, 1440, 2550, 3420, 2100)
BOOK_XP = dict(zip(EXPERIENCE_BOOK_SNAPSHOT.ids, (100, 1000, 10000), strict=True))
GROUP_LIMIT = 6


@lru_cache(maxsize=1)
def training_options(root):
    path = root / "interface.json"
    if not path.exists():
        path = root / "assets/interface.json"
    options = json.loads(path.read_text("utf-8-sig"))["option"]
    return {
        k: {c["name"]: c["pipeline_override"] for c in options[k]["cases"]}
        for k in ("修为历练类别", "修为历练级别", "经验历练级别")
    }


def targets(config, options):
    goals = {}
    for key, label in GROUPS.items():
        xp = key == "experience"
        n = config.get("experience_target" if xp else f"{key}_sets", 0)
        if config.get(f"{key}_enabled") is not True or not n:
            continue
        if type(n) is not int or n not in ((2386300, 4772600, 7158900) if xp else (1, 2, 3)):
            raise ValueError(f"{label}预设数量无效")
        if xp:
            goals[label] = {"经验": n}
        else:
            ids = options["修为历练类别"][label][CONFIG]["attach"]["reward_item_ids"]
            goals[label] = {k: n * v for k, v in zip(ids, SET_COST, strict=True)}
    return goals


def experience(items):
    return sum(value * items.get(k, 0) for k, value in BOOK_XP.items())


def gaps(goal, counts):
    if "经验" in goal:
        missing = goal["经验"] - experience(counts)
        if missing <= 0:
            return {}
        return {"经验": missing} if BOOK_XP.keys() <= counts.keys() else None
    if goal.keys() <= counts.keys():
        return {k: n - counts[k] for k, n in goal.items() if n > counts[k]}
    return None


def plan_batches(missing, rates):
    # Each stage also supplies the adjacent tier. Deduct both before planning the next tier.
    remaining, batches = missing.copy(), {}
    for key in missing:
        best = max(rates, key=lambda s: rates[s].get(key, 0), default=None)
        if remaining[key] <= 0 or not best or key not in rates[best]:
            continue
        n = ceil(remaining[key] / rates[best][key])
        batches[best] = batches.get(best, 0) + n
        for item in remaining:
            remaining[item] -= rates[best].get(item, 0) * n
    # A single stage saves a second trip if the number of sweeps is the same.
    for stage, rate in rates.items():
        if missing.keys() <= rate.keys():
            n = max(ceil(v / rate[k]) for k, v in missing.items())
            if n <= sum(batches.values()):
                batches = {stage: n}
    return list(batches.items())


def report_to_entry(mode):
    return {"attach": {"mode": mode, "result_node": ENTRY}}


def plan_override(kind, wanted, state, patch):
    node = f"找到{kind}历练具体层数"
    reco = patch[node]["recognition"]
    original = state["levels"][kind]
    # Switching from a template back to OCR must restore the locale's ROI and replacements.
    mode = reco.get("type", "OCR")
    defaults = original if mode == "OCR" else {"roi": original["roi"]}
    patch[node] = {"recognition": {"type": mode, "param": defaults | reco["param"]}}
    patch[CONFIG]["attach"]["sweep_count"] = 0
    numbers = [f"{COUNTER}{n}" for n in range(wanted, 0, -1)]
    expected = f"^(?:[{wanted + 1}-9]|[1-9][0-9]+)$"
    patch["库存保持-超过计划"] = {"recognition": {"param": {"expected": expected}}}
    patch["历练扫荡-读取实际次数"] = {"next": ["库存保持-超过计划", "库存保持-一次也不足", RED, *numbers]}
    patch[BEGIN] = {"next": [f"刷{kind}历练启动"]}
    return patch


def decide(context, config, state):
    options = training_options(REPO_ROOT)
    goals = targets(config, options)
    catalog = _item_names()
    names = {k: catalog[k] for goal in goals.values() for k in (BOOK_XP if "经验" in goal else goal)}
    if not state and goals:
        if not any(n["name"] == PREPARE for n in context.get_node_data(COUNTER + "1")["next"]):
            raise ValueError("未加载库存保持的任务覆盖，已停止")
        state.update(inventory.get_current_inventory(context, REPO_ROOT, names))
        state.update(
            runs={},
            skip=[],
            locked={},
            button=context.get_node_data(START)["recognition"],
            exp=context.get_node_data(CONFIG)["attach"],
            levels={k: context.get_node_data(f"找到{k}历练具体层数")["recognition"]["param"] for k in ("修为", "经验")},
        )
        if config["scan_if_missing"] is True and any(gaps(g, state["counts"]) is None for g in goals.values()):
            return {
                ENTRY: {"next": ["背包识别-start"]},
                inventory.AUTH_NODE_NAME: report_to_entry(inventory.LOCAL_ONLY_MODE),
            }
    if records := config.get("records"):
        inventory.apply_inventory_result(REPO_ROOT, state, records, selected=names)
    for label, goal in goals.items():
        if label in state["skip"]:
            continue
        counts = state["counts"]
        runs = state["runs"].get(label, 0)
        missing = gaps(goal, counts)
        xp = "经验" in goal
        if xp:
            books = "、".join(f"{names[k]} {counts.get(k, '未知')}" for k in BOOK_XP)
            current = f"{books}，已确认经验 {experience(counts)}/{goal['经验']}"
        else:
            current = "、".join(f"{names[k]} {counts.get(k, '未知')}/{v}" for k, v in goal.items())
        logger.info(f"【库存保持】{label}库存（当前/目标）{current}，已刷 {runs} 次")
        if not missing:
            if missing is None:
                state.setdefault("unknown", []).append(label)
            logger.info(f"【库存保持】{label}" + ("库存未知，跳过" if missing is None else "已达标，还需 0 次"))
            state["skip"].append(label)
            continue
        kind = "经验" if xp else "修为"
        group = options["修为历练类别"].get(label, {})
        default = state["exp"] if xp else group[CONFIG]["attach"]
        levels, rates = options[kind + "历练级别"], {}
        for stage, override in levels.items():
            if stage not in state["locked"].get(label, []):
                plan = parse_fixed_reward_plan(default | override[CONFIG]["attach"] | {"sweep_count": 1})
                rewards = dict(plan.rewards)
                rates[stage] = {"经验": experience(rewards)} if xp else rewards
        plan = plan_batches(missing, rates)
        gap = "、".join(f"{names.get(k, k)} {n}" for k, n in missing.items())
        need = sum(n for _, n in plan)
        msg = f"{label}还缺{gap}，" + (f"预计还需 {need} 次" if need else "无可扫关卡")
        if state.get("exhausted") or runs >= GROUP_LIMIT or not plan:
            logger.info(f"【库存保持】{msg}")
            state["skip"].append(label)
            continue
        stage, n = plan[0]
        wanted = min(n, GROUP_LIMIT - runs)
        state.update(label=label, stage=stage, wanted=wanted)
        patch = group | levels[stage]
        patch[CONFIG] = {"attach": default | patch[CONFIG]["attach"]}
        patch = plan_override(kind, wanted, state, patch)
        patch[BEGIN]["focus"] = f"{msg}，本批计划{stage if xp else f'第{stage}层'} {wanted} 次"
        logger.info(f"【库存保持】{patch[BEGIN]['focus']}")
        mode = inventory.AUTO_UPLOAD_MODE if state["account"] else inventory.LOCAL_ONLY_MODE
        return patch | {ENTRY: {"next": [BEGIN]}, inventory.AUTH_NODE_NAME: report_to_entry(mode)}
    total = sum(state.get("runs", {}).values())
    summary = f"库存保持结束，本轮已刷 {total} 次"
    if state.get("unknown"):
        summary += f"。{'、'.join(state['unknown'])}库存未知，请先识别背包"
    return {ENTRY: {"next": [END]}, END: {"focus": summary}}


def reserve(context, state):
    plan = parse_fixed_reward_plan(context.get_node_data(CONFIG)["attach"])
    if plan.sweep_count > state["wanted"]:
        raise ValueError("扫荡次数与本批计划不符")
    count = context.get_node_data(COUNTER + str(plan.sweep_count))["recognition"]
    batch = inventory.begin_sweep(context, REPO_ROOT, state, dict(plan.rewards))
    both = [{"recognition": state["button"]}, {"recognition": count}]
    return {
        CONFIG: {"attach": {"maintenance_batch": batch}},
        START: {"recognition": {"type": "And", "param": {"all_of": both}}},
    }


def outcome(context, config, state, node):
    label = state["label"]
    if node == "库存保持-已结算":
        attach = context.get_node_data(CONFIG)["attach"]
        uploaded = attach.get("uploaded_batch") == state["batch"]["id"]
        inventory.apply_inventory_result(REPO_ROOT, state, config["records"], uploaded=uploaded)
        n = attach["sweep_count"]
        state["runs"][label] = state["runs"].get(label, 0) + n
        msg = f"{label}计划 {state['wanted']} 次，选中 {n} 次并已见结算，本轮已刷 {state['runs'][label]} 次"
        if n < state["wanted"] and context.get_hit_count(RED):
            state["exhausted"] = True
    elif node == "库存保持-结算未确认":
        inventory.finish_sweep(REPO_ROOT, state)
        raise RuntimeError("扫荡结算或记账未确认，停止重试，需用新盘点核对")
    else:
        inventory.finish_sweep(REPO_ROOT, state, confirmed=node in ("库存保持-体力不足", "库存保持-次数用完"))
        if node == "库存保持-关卡不可扫":
            state["locked"].setdefault(label, []).append(state["stage"])
        elif node == "库存保持-体力不足":
            state["exhausted"] = True
        else:
            state["skip"].append(label)
        msg = f"{label} {state['stage']} {node.removeprefix('库存保持-')}，本轮已刷 {state['runs'].get(label, 0)} 次"
    logger.info(f"【库存保持】{msg}")
    return {"库存保持-返回": {"focus": msg}}


@AgentServer.custom_action("InventoryMaintenance")
class InventoryMaintenance(CustomAction):
    def run(self, context, argv):
        try:
            config = context.get_node_data(ENTRY)["attach"]
            state = config.get("run", {})
            if argv.node_name == ENTRY:
                patch = decide(context, config, state)
            elif argv.node_name == PREPARE:
                patch = reserve(context, state)
            else:
                patch = outcome(context, config, state, argv.node_name)
            patch.setdefault(ENTRY, {})["attach"] = {"run": state, "records": []}
            return CustomAction.RunResult(success=context.override_pipeline(patch))
        except Exception:
            logger.exception("库存保持已停止")
            return CustomAction.RunResult(success=False)
