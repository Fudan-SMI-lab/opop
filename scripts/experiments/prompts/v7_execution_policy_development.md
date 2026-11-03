你是框架实现 Agent。实现可关闭的通用“运行策略契约”：在 evaluator 首次执行前明确原始 worker 的执行条件，并允许 optimizer 在原目标授权范围内选择其他运行策略。交付实际代码，不增加报告角色、不写工作负载算法、不复制旧失败任务。evidence.json 是已发生的通用接口事实，不是实现答案。通信收益不要求字节或次数减少；计算、通信、CPU、内存、调度可以交换成本，最终仍按原完整任务质量及 whole-task paired/noise 判定。利用率是诊断，不是全资源满载指标。

允许输出且仅输出：
- src/kernel_optimizer/config.py
- src/kernel_optimizer/project/request.py
- src/kernel_optimizer/project/intake.py
- src/kernel_optimizer/project/workflow.py
- src/kernel_optimizer/project/agents.py
- src/kernel_optimizer/project/evaluation.py
- src/kernel_optimizer/project/execution_policy.py
- src/kernel_optimizer/project/execution_policy_contract.md
- tests/test_v7_execution_policy.py
- change.json

现有文件只改必要处；无需修改的允许输出文件保持原字节。change.json 包含 summary/reasoning/compatibility/tests/limitations/rollback 六个非空字符串。保留旧 used role MD、binding/resource/diagnostic 合同、v6、原 worker/collector/quality/noise/coverage/acceptance、默认任务行为。新实现与测试只在输出目录，不能改生产、输入、源checkout或另一份预建快照。

实际问题：math_policy_snapshot 只看精度设置，且首次记录发生在 adapter.prepare 后；控制失败分支还可能没有该快照。一个原始 evaluator 可以在真实 reset 失败后改变算法选择的全局设置，随后自比较通过，但原始运行条件已被改写。后续 clean 对比会把被改变的条件当成原始 baseline。相反，合法候选在完整质量约束下改变算法选择可能确有收益，不应把“所有策略永远不变”作为框架目标。需要能执行、能解释的区分，而不是多写一个检查报告。

范围限定为四类 PyTorch 布尔运行策略：cuDNN deterministic、cuDNN benchmark、torch deterministic algorithms 与 warn-only。这不是通用环境变量执行器，不能接受任意属性路径、eval、任意import/setter或猜测旧默认值。既有 precision/TF32/default_dtype 保护不放宽、不改容差。unsupported/read-error 与真实 false 分开保留；不可用的显式约束不能被默认为满足。根据当前实际 API 实现，不依赖 GPU 可用才读属性，也不因查询而初始化 CUDA/修改策略。

加入默认 false 的 project_defaults.execution_policy_contract。开启时给同一普通 intake/evaluator/candidate/joint optimizer 提供一个新的附加契约，走现有真实 generation snapshot；关闭时不追加这份输入或指令，旧快照重放只读已存输入。不要改旧角色MD或启动新Agent。由正常 intake 根据源码、命令、目标声明结构化 execution_policy，经 resolve_request 固定进 ProjectRequest；直接 --request 也支持同一类型。它必须在任何 authoring check/controls 之前冻结，而非从第一次通过的 adapter 反推。无契约时 portable 请求保持原字节结构/旧hash与行为；只在明确启用的新请求应用新语义。intake 无法判断原生 worker 条件时保留 unresolved/needs_input，不能把父进程设置无条件当成 spawn 子进程设置、不能用失败结果反写原契约。

契约设计由你从实际代码推导，必须可表达：各字段显式 baseline 值或继承真实 worker 进入值；源码/目标依据；原目标允许 optimizer 改变哪些字段及哪些值。默认不授予改变权，但不是全局禁止候选优化。不要编造任何任务的策略值/参数/算法。结构、未知字段、bool类型和不支持组合要严格验证；未经声明的策略变化不能被一个成功的数值比较掩盖。既有冻结 request/context/proposal 路径必须继续有效，不得因新增能力绕过 evaluator-check 或 optimizer-check 的冻结边界。新字段不能被 evaluator 的 understanding 反写。

在现有 evaluation.worker_entry 通用路径实现实际策略作用域和证据：读取真正 worker 在 adapter import 前的状态，显式应用原契约 baseline（inherit 不写）；观察 import、prepare、reset/原始执行、候选安装/执行和清理等实际边界。原始阶段的非声明变化应使本次结果无效/失败并保留具体字段、阶段、rank、期望/实际、完整错误；不能自动改回来再继续运行以“修到通过”。候选阶段只允许冻结契约允许的变化，完整质量、旧 math-policy 保护、clean timing 和 acceptance 仍独立。框架拥有其明确应用的策略作用域，退出时恢复进入状态，保留恢复失败且不掩盖原始异常。遵守现有 binding/resource 清理顺序，不释放借用PG、不GC/empty_cache、不全局patch库函数。状态采样并不能证明阶段内部从未短暂修改，合同应如实说明。

证据必须在失败路径也持久保留：adapter import/prepare 异常、reset/quality失效、binding安装或清理异常；不能只附在成功结果上，也不能改变原异常类型/traceback而丢失主因。应在实际context.output内有每rank独立路径/完整可解析记录，并由返回结果或异常提供查找入口；只保留公开布尔策略和既有精度证据，不收集私有环境/provider内容。前后hash不是文件系统隔离。采样/比较/序列化在 clean 计时之外，不引入额外 workload 调用、GPU同步或计时内collective。分布式不允许一个rank因策略不符提前离开而另一个进入下一轮workload collective；在现有安全的对称边界协调失败，不能制造asymmetric collective/timeout测试。

新测试覆盖真实行为：旧未启用portable/default-inputs不变；启用时正常intake→request→evaluator/optimizer附加合同及真实快照捕获（使用真正RunStore目录）；合法baseline继承/显式设置、import/prepare/reset漂移、允许/不允许候选变化；unsupported/read-error；恢复与原始异常并存；失败结果/证据路径完整。可用受控替身覆盖错误边界，但明确范围。至少一个微小 CPU LocalExecutor/evaluation.worker_entry 实际端点检查真实 worker 的阶段记录与恢复边界，不只调用纯函数；可以在同一测试中分别执行事先定义的成功/策略违规端点，不能运行旧失败模型/任务。若使用Gloo，严格对称且只验证通用语义。无GPU、下载、安装、额外CLI集成项目或性能声明。不需要制造旧版本无法支持的新feature失败。

生成期间只读提供的通用源码、已安装库及自己的输出；允许纯CPU语法/静态API检查。禁止pytest、worker/PG/GPU/完整CLI或集成执行、嵌套Agent、包/仓库/源码副本、overlay、PYTHONPATH/sys.path/sys.modules绕行、私有provider/history、旧任务内容、删除证据或生产覆盖。不要通过mock全链路声称原生验证。外层预先创建小src/tests/pyproject原版与修订快照；固定原八测试文件一次，修订同八加新测试一次，各600s。首个外层失败保存，不自动再生成/修复/重试/应用。输入及两份快照在应用允许输出前会验证。仅允许生成阶段普通语法/输出合同repair。

最终只列实际输出路径和真实限制；外层尚未运行的测试不能声称通过。实际代码/测试审查支持后才在新的普通真实任务使用；不修复或重跑已关闭任务，不把CPU策略接口证明写成CUDA/NCCL/Graph通用性或性能收益。
