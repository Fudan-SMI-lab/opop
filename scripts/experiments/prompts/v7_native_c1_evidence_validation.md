你负责生成可执行的通用原生 C1 集成 fixture。任务是执行已有采集路径并保存可核对的证据，不修改生产代码或编写新的 collector。使用 inputs/task.json 的固定事实；seed/warmups/repeats/continuous_steps 分别为20261103/1/2/2，真实任务输入为准。

输出 native_c1_validation.py、adapter.py、validation.json。entry 提供 run(context)，全部 fixture 代码限前两份 Python 文件。validation.json 的 summary/coverage/limitations 均为非空字符串，是执行前说明，运行时不得覆盖。最终实际结果由执行生成，不提前填成功。

外层只执行一个新鲜 LocalExecutor 两 rank NCCL endpoint。框架提供 CUDA 设备、租约、UUID 绑定及默认 PG 的初始化/销毁。entry 内依次调用真实 project.evaluation.worker_entry 两次：原始 controls，确认有效后，独立新目录的 profile。两次保存完整实际 request/context/result，使用相同质量定义、warmup/repeats/continuous_steps 和 communication='auto'、required_observations=[]。不启动其他 LocalExecutor、子 worker、Agent、可选 collector、优化搜索或候选。不要把同一 trace 重跑到包含期望字段。

独立设计一个很小的普通 Torch CUDA adapter，实际 nn.Module/model 暴露符合当前 adapter.models 合同。每个完整 run 有真实同步 NCCL all_reduce 和 all_gather，输入随 rank 和连续步骤变化，两个 rank 同样的 collective 顺序。小整数/二进制可精确表示的数学可独立计算完整输出，质量0/0，两连续步。普通 eager 执行，不要求 CUDA Graph，不用预训练模型/安装/编译优化/输出缓存；持久张量和临时 fixture 张量目标小于1MiB/rank，不把它声称为整个进程 VRAM 上限。生成期间不可运行 GPU/PG 或完整集成。

通过现有 evaluator 的 profile action 使用真正 discovery.capture、trace.associate、communication.normalize；采集器和匹配实现不能替换、包装纠正、注入伪造 metadata 或手工重建生产分组。保留完整原始 trace、discovery、capabilities 和实际调用/输入/输出观测。使用现有 communication.match_ranks 对两 rank 的本次 observations 做一次原样跨 rank 汇总，保存完整返回值。读取另一 rank 文件前按相同顺序同步，避免把异步文件写入当缺失。

执行验证必须能核对 controls 全部原 gates/完整参考、profile 完整运行实际输出与独立数学、真实 run/reset/observe 次数和计数所属窗口。可在计时外保存已产生的观测；不要为了形成证据再运行 workload、在 profile 窗口内写大文件或改变 native collective 语义。不要用仅与实现相同的计算公式替代完整输出比较。

区别实际通信 kernel 数量、逻辑 collective 数、调用关联、逻辑 payload、参数 ownership 和跨 rank 身份。核对每个已经声明为 observed 的字段在本次 raw trace/association 中的直接来源、单位及范围。实际 metadata 缺失、关联歧义或 C10D/NCCL 低层未暴露时，保留原 unknown/unmatched/incomplete；不能根据 kernel 名称猜协议、流量或 sequence，不能按时间接近/顺序手配 rank，也不能用额外 barrier 的元数据冒充 workload 通信。保存相关原始 metadata 行及能复查的来源索引/键，不增添生产字段或补写 trace。集成执行通过不等于所有关联已建立；观察到未知不是允许伪造成功的理由。

所有归一化/跨 rank 汇总保留原值和完整尾部。profile 耗时是受扰动窗口，不是 clean 基线或可回收加速；不做性能接受、因果收益或通信缩减结论。借用 controls 参考只读，保存其目录 inventory/hash 前后一致性。默认 PG 在两次 evaluator 返回后仍可正常通信；只清理 fixture 自己拥有的资源，不销毁框架 PG，不调用 GC/empty_cache/猜测 shutdown/异常吞掉/强杀。不做异步 CUDA 故障或不对称 collective 测试。

每 rank 返回 status 为 passed/failed；tests 为非空 {name,passed,detail} 列表，coverage 为实际证据字典，limitations 为列表。records 包含绝对路径 controls_result、profile_result、controls_request、profile_request、discovery、trace、cross_rank、observations，全部位于 context.output 下且 rank 文件名互不覆盖。两个 request 文件必须是实际传入 parameters.request 字典，不是摘要。两个 result 必须为原样 worker_entry 返回值；discovery/trace 为框架实际路径，cross_rank 为原样 match_ranks 返回值，observations 保存实际完整小输出、计数及证据来源。机器只检查文件形状/实际core/哈希/参数，最终仍会逐项检查语义。失败保留，不篡改字段让机器检查通过。

使用当前正常 framework import 和 inputs/worker-environment.json 的解释器；不调整 sys.path/PYTHONPATH/PYTHONHOME/PATH/VIRTUAL_ENV，不 sys.modules 注入、不复制源码/建立 overlay，不修改生产或旧 checkout（临时后恢复也禁止）。不读私有 provider、旧角色历史/实验失败或旧候选，不启动子 Agent。允许小型非 GPU API/语法检查，所有实际命令会被审查。只读取必要的通用输入和当前库 API，不扩大为报告角色或额外实验。
