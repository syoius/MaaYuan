# 星石本地识别运行资源

正式识别使用 `agent/utils/` 下的 Python 实现。此目录只提供 `StarFieldResolver`
读取的 `star_catalog.json` 和 `ocr_aliases.json`；目录和别名保留原有 YuanStar
映射。Python 算法及这两份资源随 agent 一同打包，测试夹具不进入安装包。
Python 移植来源和关键兼容规则见 [星石 OCR 说明](../../../docs/star-local-ocr-shadow-checkpoint.md)。

名称仅按目录和别名精确匹配到统一名称，未知名称仍停止确认。名称清洗和等级
判断同时接受“级/級”，负等级同时拒绝“负/負”。字段识别复用现有 Context
的默认 OCR 模型（简繁资源均配置 PP-OCRv6/small），不做全局繁简转换。
经验页按图标颜色分类；选项卡、完整排列和内容覆盖均确认后，缺项才可补零
（含明确空页）。有图标但数量未知或种类重复时仍停止确认。

在 `👆 百宝箱 → 星石背包整理 → 扫描范围` 选择完整背包（默认）、仅橙星或橙星＋紫色主星。
三个范围都会读取未筛选的经验星曜。同步成功后，本次上报的星石会整体替换云端背包，
未选中的品质不会保留。开启「本任务使用其他连接码」并填入连接码时，优先使用任务码。
旧截图上传任务及其专属开关已移除；请使用具有 `star:sync:write` 权限的账号连接码。
需要 720×1280 模拟器画面、支持真实 end_hold 的当前 Controller，以及已加载的
Maa OCR Resource。任务复用当前 Context，不创建第二个 Resource 或 Tasker。
PlayCover、其他分辨率和跨平台设备行为尚未实机验收。

完整背包结果位于 `debug/star-local-ocr/<run_id>/`，范围扫描结果位于
`debug/star-local-sync/<scope>/<run_id>/`。每个范围的 `latest.json` 记录最近一次运行。
同一范围内按服务地址和账号分别保留待重传批次，切换账号后互不影响。
完整背包的 schemaVersion=2 保留 v1 的主星/辅星实例字段，
经验部分采用 YuanStar 的 `orangeCount`、`purpleCount`、`whiteCount`、
`complete`、`warnings`。整体 `complete` 要求主星和辅星完整、背包容量识别可信，
且游戏当前数量与最终实例总数一致。经验部分单独记录完成状态，待补全的品质
数量为 `null` 时保留 `experience-results.json` 供排查。仅显式识别到 0，或完整确认
经验页后缺失的种类，才输出 0。

两类请求都使用 `maayuan-star-inventory` 格式。完整背包通过
`/open-api/star/inventory-sync` 提交版本 1 的请求。范围扫描通过
`/open-api/star/inventory-sync/scoped` 提交版本 2 的请求，`scope` 为 `orange` 或
`orange_with_purple_main`。范围内的主辅星须完整，选中数量可以小于游戏背包总数。
服务返回 404 或 405 时保留原批次，等待服务更新，不转为完整背包提交。
两类请求始终带有 `experience.orange`、`experience.purple`
和 `experience.white`，各自保留确认的整数或显式 `null`，三项均为 `null` 时也会发送。
扫描期间暂存逐页记录和截图。健康同步成功后只留库存、精简摘要和回执。
单纯同步失败时保留原请求、账号绑定和错误结果，用原账号、原服务地址和相同范围重试同一个
`scan_id`。识别异常或经验数量不完整时，额外保留最近四次手势、最多两页识别记录和六张相关截图。
仅本地扫描成功和用户主动停止时也会收敛本次诊断。未绑定账号的旧批次保留在本地，重新扫描。
开发采样可在安装目录下创建 `debug/keep-star-level-samples.flag`，以保留原始数据；正式发行包不包含该标记。
只有回执中的批次和账号匹配、状态为 `synced` 且 `generation` 是整数时才确认成功。

若服务端不支持经验数量 `null`，含未知数量的请求可能返回 `422 star_sync_invalid`。

同步成功会显示本次上报的主辅星数量，完整扫描还会显示背包容量。符合条件的密探佩戴自动保留，
旧养成计划仍由用户在 YuanHub 选择继承。连接码和传输目标沿用通用连接配置。

普通运行只导航当前入口一次；三入口覆盖验证是独立诊断参数。
主辅星滑动后以 200 ms 为目标周期检查稳定性，确认连续稳定帧后立即继续，最多等待
8 秒；前进、反向恢复、落点修正和页底确认共用此上限，名称位移与累计位移阈值不变。
逐页不可变检查点保存原始字段及来源截图；日常关闭重复 Context 全量 JSONL
和 debug crops。发生错误保留有效实例、error.json 和上述局部证据。
