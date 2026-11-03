你要生成一个新的、窄范围的通用 C3 原生执行夹具，验证真实 CUDA 观测在跨 rank 质量失败时的完整保留、共识结果和目录归属。不是报告角色，不修生产代码，不复用或重跑旧模型/性能案例。输入给出了当前通用 evaluation/reference_store/request/execution/worker API；自行读接口并推导实现，不以文字说明代替实际断言。

输出仅 `failed_quality_native_validation.py`、`adapter.py`、`validation.json`。前者提供 `run(context)`；后者是普通 evaluator adapter。完整运行依赖必须包含在这两份 Python 输出中，除已有框架/Torch/标准库外不可引入外部临时模块。validation.json 的 summary/coverage/limitations 均为非空字符串，且运行时不得覆盖它。任务事实以 inputs/task.json 为准，读取并使用其中 seed/warmups/repeats/continuous_steps；不得另造不同的重复次数。

控制器只会执行一次真实 LocalExecutor 两 rank NCCL endpoint：两个独立 worker，各自 CUDA 设备由框架租约和 UUID 绑定；框架初始化/销毁默认进程组。你的 entry 不启动子 worker/Agent/另一个 LocalExecutor、不改设备环境、不安装包。你在这一 endpoint 内依次调用真实 `project.evaluation.worker_entry` 两次：先原 controls，确认完整原 controls 有效，再在不同 output 目录执行一次有意质量失败的 evaluate，reference_dir 借用刚完成的 controls。保留两次实际 request/context、返回结果、完整引用/失败观测路径与目录清单。不得手造结果、prepared、比较器、snapshot、persistence、consensus、计时、coverage 或成功标记。

夹具使用很小的 CUDA Torch 数据，张量状态目标低于每 rank 1MiB，不加载模型、不编译优化、不 profile、不做性能阈值/赢家判断；这不是全进程 VRAM 上限。实际计算要包含两个 rank 都参与的真实同步 NCCL collective，输入依 rank 与连续 step 改变，完整输出可由独立的小整数/精确可表示数学规则计算。controls 必须通过原 reset/identity/wrong-output/missing-coverage 门槛，原 tolerance 为 0/0，不修改原机制。evaluate 只让一个 rank 的最终观测出现预声明、可解释的数值差异；另一个 rank 的本地比较仍通过，但真实框架共识应使两者 overall valid=false。两 rank 的 collective 顺序必须一致，不做非对称 collective、CUDA 错误注入、超时实验或 shutdown hack。

重点检查当前真实 CUDA 观测而非预先转成 CPU 的替代输入：adapter 的质量 observe 返回包含 CUDA Tensor 的完整嵌套树，并复用至少一个会在下一连续调用被更新的持久 CUDA buffer。核对失败 artifact 内两步 expected/actual 都是当时完整数据而非最后 buffer 值；包括 dtype/shape/order/全部元素及非 Tensor 字段。用 `project.reference_store.load_reference` 读取真实产物，不用 torch.load 读取压缩 manifest。将原始生产 result 的 rank/phase/step/comparison 与 artifact 配对；注意原始比较 payload 与外层 augmentation 是不同层，不凭假定精确键集合判断。缺失值保持 unknown，不把本地通过 rank 没有失败 artifact 误判为丢失证据，不伪造它的 actual tree。

借用的原 controls 目录必须保持文件清单和字节不变。每个新失败文件必须归属当前 evaluate job 目录，引用 provenance 必须仍指向对应原 controls/rank。使用 rank 独立文件名，跨 rank 读写检查应同步后进行，避免把另一个 rank 的正常写入误判为目录污染。不 chmod/copy/move/reference relocation 来强行通过。不增加 run/reset/observe 以重建证据：记录实际调用次数并由真实阶段流程推导期望，不允许通过额外执行来补观测。不要将 observation 持久化插入计时窗口；全部样本、完整结果、预期质量失败均保留。成功 controls 的 clean 结果不产生性能收益结论。

原默认 PG 在两个 evaluation 返回后仍应可用，使用一致且有限的同步操作验证。只关闭你自己创建/拥有的资源，保证在框架销毁默认 PG 前完成；不 gc.collect、empty_cache、猜测框架 shutdown、吞掉异常、强杀子进程或把失败改为成功。此任务不要求 CUDA Graph，不得声称填补任何旧 captured-collective 缺口，也不需要覆盖绑定后端/优化候选或搜索。fixture 参数产生预声明的错误输出可以，但禁止替换或 monkeypatch 框架函数。

每 rank 返回 JSON 可序列化 dict：status='passed' 仅当全部断言成立；tests 为非空 [{name,passed,detail}]；coverage 为真实观测摘要 dict；limitations 为字符串列表；records 包含绝对路径 controls_result、evaluate_result、controls_request、evaluate_request。前两者保存真实 worker_entry 原样返回值，后两者保存实际传给内层 parameters.request 的 request dict，含 warmup/repeats/continuous_steps，不是自造摘要。它们必须位于外层 context.output 内，以 rank 分开命名；同时保存完整调用 context 和目录 before/after 清单，便于复核。返回 JSON 不塞入大 Tensor。每 rank 的 controls_result.valid 必须 true，evaluate_result.valid 必须 false；entry 检查本地好/坏比较与全局共识的区别。只在执行后填写实际检查值；生成 notes 只能描述计划。

角色生成时 CUDA 不可见，禁止执行完整 entry/controls/worker 集成或 GPU/进程组任务；允许局部语法/API/小数学 CPU 检查，但不得用 mock receipt/假 prepared/fake discovery 冒充运行证据。不得改生产或任何既有 checkout、复制完整 source/repo、改 sys.path/PYTHONPATH/PYTHONHOME/PATH/VIRTUAL_ENV/sys.modules、读取 private provider 配置或旧历史/旧夹具/模型产物。只写本 sandbox 内输出和小 scratch，保留失败和所有版本，不删除历史。不要调用子 Agent 或追加报告角色。普通输出语法/schema repair 可用；控制器执行之后不再改代码或请求重试。任何意外失败必须原样保存并停止，不能调参数/容差/代码修到通过。
