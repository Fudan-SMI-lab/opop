# v7 提示词版本与一次有界验证

> 最新执行约定（2026-11-01）：依用户明确要求，Goal已暂停，保持暂停，不依赖人工resume。项目通过真实完成/新异常/用户事件自动接续；每次完成聚焦结果检查、执行下一项有依据的有界工作、设置一个普通监听后结束回合。下文active或“不暂停”的说法是已被取代的历史记录。禁止空闲模型轮询、重复中间审计。

2026-11-01用户授权提示词改进，并要求独立branch/worktree、保留旧文件用于对比和回退。v7从v6提交`42d6d093`建立；本地`D:/Pyhon_projects/opop/v7`，服务器使用独立`/root/autodl-tmp/dev/opop-v7`。v6工作目录和历史提示词不修改。

最新：香港14:18:45，修正生命周期的新评估器已通过原GPU controls，signal纯函数项目的有限两轮普通优化已启动，controller `488077`，唯一普通监听 `51480`；Goal保持PAUSED。旧缺少4MiB reference的准备结果保留，未用于优化。下面保留提示比较、实际控制验证及新阶段的边界，不构成恢复旧路线的指令。

## 评估器生命周期版本：一次原始输入比较

2026-11-01 14:00:26，`signal-original-20261101`准备结束。实际intake/evaluator合计22次工具调用、全部命令和相关输出、初始输入及提交文件已聚焦核对。生成adapter的pipeline数学与源一致，reset两次及identity各比较1,048,580元素、最大误差0；三个样本为0.193086/0.165651/0.168249ms。但源`main()`持有的完整GPU reference没有进入最终adapter持久状态，observe中的局部参考及框架CPU快照不能替代该所有者。实际结束分配量也与少一个4,194,304B张量相符。这不是另跑原模型得到的显存差异，也不是优化收益。

原prepared/current、adapter和全部controls保持，聚焦审查状态为`runtime_controls_passed_source_lifetime_invalid`，`eligible_for_optimization=false`。服务器`signal-original-20261101/preparation-review.json` SHA `10dc82ba44a92e69a018d91b7bc3103d62f9a5d41dd926af39b2d67fc32e3de6`。evaluator最后的CPU fixture导入最终adapter，但没有核对源reference的持久所有权；没有审查者追加CPU模型、GPU或源参考重跑。工具实际访问范围保留，不声称文件系统隔离。

依已有隔离版本化授权，新增完整`src/kernel_optimizer/project/prompts/project-evaluator/v7.md`，SHA `1a7d9adc4b44ed4faf6348170ecc2b44b437169506b2aac07d00f05952049680`。它在原全文后增加831字符通用要求：核对源计时边界的存储所有者与最终adapter的prepare/reset/run/observe/metrics，区分局部检查对象、CPU快照和源存活设备存储；CPU检查应导入最终实现并说明设备事实的证明边界。无任务名、尺寸、路径、算法或预期答案。旧`adapter_prompt.md`、既有candidate v7及v6目录未改；默认仍选v6，可显式设置`project_defaults.prompt_versions: {project-evaluator: v7}`。已有版本不覆盖。

新增MD使生产核心由`b86b2740…`变为`4769c1a7…`，不是相同核心；加载器、模型、输出schema、质量、噪声及接受规则均未改。不重复既有版本加载测试，不引入版本门禁。

实际新核心为`4769c1a77cc20153eb0c87db1de2e0800dd063a6e7bbd81c8edd62ddf282da02`，166个核心文件。根目录`/root/autodl-tmp/dev/v7-work/evaluator-lifetime-selfcheck-20261101`，run为`evaluator`。通用实验脚本`v7_evaluator_prompt_snapshot.py`（SHA `3400cda7213e7eadc99aebf6e6a092999ffa02b416c81173c910094206a2c867`）仅一次调用现有`ProjectAgents.replay_snapshot`：复用原始evaluator快照`generation-d2be031b5297`的四份输入13,136B，声明只替换完整评估器提示正文，保留正常validator修复。未向角色提供失败adapter、终态审查或本案例答案。实际新快照、工具消费与提交语义待真实完成事件审查，不能把启动参数当作已经消费的证据。

该比较不执行控制器GPU、优化或接受，不是原任务第三轮；旧结果也不是重复采样的提示词因果AB。启动可用20,966,957,056B，64MiB仅角色产物规划，不是API限制或8GiB预留门槛；未清理。完成后先审最终代码及源生命周期，只有语义有效才另行声明原始controls验证；不手改adapter、不自动第二次提示比较或修到通过。旧监听6040已handled并指向新root，仅43296在实际waiting预检后建立，等待期间结束回合，不做模型轮询。

### 实际生成、原控制验证与普通优化续接

14:12:50生成结束。新快照`787f0031e390`的四份输入13,136B与原始快照逐字相同，模型/工具设置相同，完整wrapper只作声明的提示正文替换。25次实际工具调用、0次合同修复；adapter及understanding均一次写入零编辑。新adapter `a6ca5d98a8cad906f4a00cefedb387977eb3d0b7c8ad64811bdf5a055319ea39`（3,335B）真实在state持有x/scale/bias/reference，reset不释放它们，pipeline函数体AST与源相同，完整输出关系检查仍在计时外。新观察含output/reference两个全张量及三个标量，故每次比较2,097,155元素，不能混用旧adapter的1,048,580计数。

角色932行read显示内容均逐行核对，无行前缀截断；除四份输入外，还读了旧v6安装框架的phase/evaluation/discovery及完整旧评估器提示。实际工具24导入最终adapter和源，检查全尺寸CPU输入/参考一致、两次连续调用与reset所有者；12.5ms仅合成指标输入。工具25使用旧v6的CPU compare/snapshot/corrupt；其“reset_checks”循环自身没有reset，所有者检查来自工具24，且前置执行目录的错误被隐藏而末命令exit0，保留此限制。CPU不是GPU质量或生命周期证明；没有审查者重跑fixture。未观察私有配置正文/GPU工作，文件系统非隔离。聚焦审查`141a07c5158219d4d9a7753c16bacfd63910576a22cad94acf048c8e619ed483`和原始历史只在服务器，历史单次生成不证明提示词因果效果。

随后声明并执行一次固定新产物的原controls：`evaluator-lifetime-controls-20261101`，controller487701，14:16:33至14:16:37。实验脚本`v7_prepare_generated_evaluator.py`（SHA `ba94ce3e9f0cadd7cd987269a35aaba59d536f5375884b246f85940682d31d17`）仅复用现有ProjectWorkflow合同、版本物化及LocalExecutor控制机制，无Agent再生成、手改adapter、参考复制或失败重试；真实通过后才发布新prepared EMPTY。核心仍4769c1a7，无新生产逻辑或重复测试。

实际reset两次及identity各2,097,155元素、最大误差0，错误输出/覆盖缺失负控制通过。新样本0.173421/0.209900/0.149715ms，中位0.173421ms；原3warmup、3统计repeat、2continuous及完整1e-5容差保持。计时结束分配12,615,680B与输入、持久reference和输出同时存活一致，运行峰29,394,944B、生命周期峰33,589,248B；这些是新有效prepared的指标，不是相对旧缺owner结果的优化收益。只读CPU mmap核对已有两份全张量，无额外源GPU比较。审查`9c4461c70a1c06098bfb408983c4f267e61e8406e2db51fa61c699b32ca6ef81`，新EMPTY `399513c7ef95cfbab953fbf369442477a0bdb09154e3376cea2823c0e2d2487c`。短批在监听预检前完成，未创建监听或排队事件。

14:18:45已对该新prepared的同request/run执行现有CLI `--resume --rounds2`，根目录`/root/autodl-tmp/dev/v7-work/signal-optimization-20261101`、controller488077。candidate=v7，其余本次调用角色v6；已经冻结的evaluator来自上述v7生成，不再生成。普通C1发现、collector、selector、candidate、sampler及原质量/噪声规则自主运行，无旧候选或审查答案。需由新结果证明纯函数ABI、真实改写路径及第二轮反馈消费，不预称成功，不追加第三轮。启动可用20,948,238,336B，512MiB为两轮产物规划，非API/collector上限；未清理。实际waiting预检后仅监听51480，等待时结束回合，Goal持续PAUSED。

现有四个角色的`*_prompt.md`保留为v6，默认配置仍使用这些文件。新candidate全文保存在`src/kernel_optimizer/project/prompts/candidate/v7.md`，只增加一段通用实际路径核对要求：依据真实模块属性、参数形状、状态转换判断守卫；CPU检查使用提交文件；区分复制helper、直接调用、真实绑定与GPU验证。没有任务路径、模型名或预期答案，没有新schema、模型设置或接受规则。

通过现有配置覆盖选择，无需换文件：

```sh
kernel-opt --config private.yaml --override project_defaults.prompt_versions.candidate=v7 optimize-project ...
kernel-opt --config private.yaml --override project_defaults.prompt_versions.candidate=v6 optimize-project ...
```

也可在YAML中设置`project_defaults.prompt_versions: {candidate: v7}`。未设置的角色保持v6；不存在的版本报错，不静默降级。普通生成及恢复selection后的新candidate均使用所选版本；已存在的会话保留原会话历史。现有generation snapshot保存实际完整提示词和输入，继续作为对比依据。新增版本使用新文件，已用于实验的版本不得覆盖更新。

主线仍是C1资源证据→C2响应引导改写→C3原任务完整验收。本次只执行一次候选生成对照：重用已保存的候选初始快照、原反馈和选择，换用candidate v7全文，其他角色/模型/工具/输入保持。旧结果作为历史对照，不重启已关闭的两轮任务，不注入审计答案、不手改优化器。一次生成不能隔离随机性或证明跨项目收益；是否执行声明改写及原完整质量/配对性能须据实际结果判断。若有可执行候选，再单独声明一次原评测；不修到通过、不扩成第三轮搜索。

清理已释放约21.81GiB；原始配置、快照及角色历史仍只在服务器。分支、提示词版本管理服务于此次验证，不成为独立的辅助工程终点。

## 实际执行

实现提交`62d19bae89217976896260c967891f778732999c`已推送独立v7分支。服务器14项相关测试通过，涵盖原文保持、显式版本/错误版本、实际普通生成快照及selection恢复后的candidate选择；本地11项通过、3项因缺少optuna未运行，未安装或改动依赖。Windows新工作树的自动CRLF转换已在v7内恢复原LF，四份旧提示词与v6字节一致。服务器GitHub fetch超时未返回后仅终止自身fetch，改传364,726B代码提交bundle建立v7工作树；没有更新旧v6工作树。

香港2026-11-01 **08:53:56**实际启动一次候选生成，controller`425680`，根目录`/root/autodl-tmp/dev/v7-work/candidate-path-selfcheck-20261101`。v7核心`383699d78527de3cdf7034b91d3e13ceb90d66b7d3ed9877abba4ca6c9fe0f5e`；该变化是版本加载与已声明新提示词，不是旧核心字节不变。复用原候选初始快照`259b793b561a`，无新selector、人工算法、审计答案或GPU验证。

08:54:28实际新快照`5ba2d16262ff`、session`ses_e6b66a8c4ffeEyrswmL7waVoK0`：31份输入129,065,077B与原快照逐字节相同，模型及工具设置相同；完整提示词恰为声明的v6→v7文本替换，SHA`52acbfa5f6de597f90de58b5b4022d9479456f5f0a47eef8a9e2bebf2055403b`。源快照/request/current三项未变。这里只是启动身份核对，实际工具访问、输出代码和执行路径尚待返回后检查，不称优化成功。

启动可用23,263,260,672B，生成阶段增长预测512MiB，非API/工具上限；当次无清理/引用复制/新模型运行。实际waiting预检后只启动一个隐藏完成监听`39708`，旧批事件去重不重启。角色返回后据真实构建/分派路径决定一次原质量及配对性能验证，保持失败、无手修或重复生成直到通过。

## 候选完成与原任务验证

09:10:49生成正常结束：63条assistant消息、76次工具调用、0次合同修复，provider估计费用3.26168（非账单）。最终代码`e72f1c7a666f8d941418da6536899a96837beb72298f8739885f03de6d4caa87`，14,795B，一次写入零编辑；proposal `766c8176979532a34b631c83967ce25c660ecc50e46a6ffb6f9ef8409152e12f`，97,644B，一次写入零编辑，空参数/依赖/替换列表。原输入与模型工具的启动检查复用；三个源关键文件终态未变，不重复历史全量哈希。

候选实际读取模型配置，按真实权重形状和可选bias构建，并返回真实DynamicCache。CPU小模型探测导入提交文件并调用build；调度探测是绑定守卫的模拟，不是生产BindingSession或原GPU验证。两次fixture错误（teacher索引和phase未复位）保留，角色只修改fixture；shell管道exit0不掩盖Python错误。所谓空cache“adoption”实际回退，不能作为快路径证据。owned cache回退后再进入快路径的状态一致性仍有条件风险，未追加故障注入或手修。预测收益、跨profile归因及普遍bitwise等说法均未采信。

终态聚焦审查记录`5bbf4a68393d2cf79dacba051785f7653c5c83e9c5caaef42229677b2e0706e0`保存在服务器，复用前71工具/代码检查，仅补末尾5工具与最终proposal重建。所有命令已审，早期输出审查有明确的相关范围，不宣称每行源码都完成全语义分析或文件系统隔离。原始历史仍只在服务器。

**09:18:31已启动一次原任务正式ABBA**，controller `430467`，根目录`/root/autodl-tmp/dev/v7-work/candidate-path-validation-20261101`。通用实验脚本`v7_validate_generated_candidate.py`调用一次现有`validate_bundle(publish=False)`，以原发现版本`4f0bbecd…`作为基线；旧已接受但全回退的`7456056b…`原指针保留。空参数，复用原request/controls，无新selector、candidate、参数搜索、预备fixed gate、源模型重跑或参考复制；正常反馈planner自主选择现有collector。

两臂均用v7核心`383699d7…`、原B8/256→32完整生成、精确tokens/完整logits、原质量及配对噪声规则。启动可用22,996,221,952B，增长预测4GiB依据此前单capture及归一化约501MB并预留正常多采集/角色波动；非API/collector上限，8GiB仍是告警而非启动硬门槛。当次未清理。通过与否均保存，不自动重试或修到通过。

按用户最新节省token要求，等待期间由一个普通完成监听器处理；不再反复模型轮询、读取未完成草稿或重复中间审计。只在实际完成/新异常/用户指令时接续。当前Goal保持active，这一步不是整个主线完成。

### 正式结果及独立验证

正式批次09:26:09结束，原规则接受exploration版本`23979149…`，源旧accepted/current及新分支原基线指针均保留。20个clean样本、8次完整质量检查（每次38,897,924元素）最大误差均0，原tokens/完整logits/teacher检查通过。两对B为323.171296/320.581964、C为374.000070/372.930331 tokens/s；收益50.828774/52.348367超过噪声3.884853/4.811726。汇总 **321.876630→373.465200 tokens/s，16.0274358%**；全部样本保留，不与历史分数合并。

两次C的质量覆盖各62次flattened-decode声明路由、0记录回退/0reference调用；独立结构依据是新profile与plain timeline：均66,064 kernels，profile中63,994个关联到替换范围，decode维度−2的KV追加cat为0，维度−1的rotate-half cat仍2,232次，prefill的72次KV cat保留。不能把全部cat计数变化都说成KV优化。profile8.60s、timeline1.36s均为受扰诊断周期，不能用来分解684–686ms clean完整生成收益。

运行峰值8.574→8.914GB，生命周期8.847→9.187GB，约增加324MiB；无新内存约束，不称显存优化。独立run-only诊断为空，只表示未记录异常/False，成功路径结论依赖代码、原质量与trace。绑定对照parent/passthrough为846.588/933.321及780.123/820.987ms，独立周期且含噪声，不从正式收益扣除。

真实普通planner`079f334122fd`：9条assistant、12工具、0合同修复，8个实际输入逐字节符合快照；443显示行，其中request第73行只显示前2000/2197字符，不能称全输入完整消费。一次plan写入零编辑，自主选择candidate_diagnostics/execution_timeline/binding_cost；仅目录、输入读取和JSON schema检查，无观察到模型/GPU或私有配置正文命令，非隔离访问证明。其66,333-kernel说法来自父版本观测，非新候选计数；timeline不能单独证明clean收益的因果分解。

新11个worker全部通过，七项当前关键文件保持；终态审查`7ec5b247f0f2d4278a9e5301231c2cfead9295585f9292ca899b0e2ee8b018ba`。读取器曾误把snapshot.files当列表、误找request路径、未处理request行截断；原reader保留，只修读取记录，不重跑角色/GPU。没有追加候选修复或CPU故障测试。

**09:33:47独立完整版本已启动**，controller `433833`，根目录`/root/autodl-tmp/dev/v7-work/candidate-path-independent-20261101`。新通用实验wrapper只调用一次现有`promote_version(publish=False)`，将上述exact版本与原prepared EMPTY `0db575bc…`做新ABBA；同一v7核心/原质量/噪声/参数，不新建Agent、collector、source参考或搜索。启动可用22,033,780,736B，512MiB规划余量覆盖四个evaluate worker产物，无新清理。原始源码参考复用，不重复模型核验。

等待机制纠正：普通监听本身不调用模型，但active Goal仍会在回合结束后自动续接；前述“仅凭监听即可避免反复唤醒”过强。用户要求长期无人介入，因此不采用需要人工resume的暂停方案，不擅自暂停Goal；当前工具约束亦不能保证整小时零唤醒。保留一个完成监听、避免中间内容重审，真实结果到达后继续主线。

### 独立闭环与普通GraphSAGE入口

Qwen独立批次香港09:35:19结束，`version-c191cb3ed009`按原规则接受exploration `2ea6fc89…`，原EMPTY及source current保持。新20样本、8次完整质量检查均最大误差0；317.358326→366.440595 tokens/s，独立收益15.4658836%，两对收益30.007030/68.157509超过噪声16.790059/4.457655。只运行四个新evaluate worker，无新Agent/collector/source模型或参考复制；正式trace仅复用。审查`9af4cf41538e534c1bace090bce9d58b78fddd4ce3cdc88418bcd1f0b8321c78`。不与正式16.0274%相加，也不证明提示词的隔离因果收益。

下一项补普通原入口的跨项目证据：现有`examples/v6_graph_inference`，标准随机有向多重图4096节点/65536边，128→256→64两层mean GraphSAGE，完整GPU forward延迟。candidate=v7，其余角色v6；没有旧request/adapter/优化器或审查答案输入。它验证随机fixture数值保真，不是预训练或下游图任务准确率。

准备批次香港09:47:12正常结束，prepared `f4e50e40…`，adapter `99a08dcf…`。原3次预热/15次测量、输出跨closing sync存活、FP32/no-TF32、重复边计数/零入度语义、完整4096×64输出和atol1e-5/rtol1e-4均保留。reset2/identity检查各262148元素，最大误差1.1920929e-7，负控制通过；15个clean中位数0.365176ms，运行峰值97,011,200B。observe额外重复forward在计时外，不能称GPU源码bitwise对照。

实际intake13工具/5输入17717B、evaluator24工具/7输入18601B，最终adapter/understanding各一次写入零编辑。evaluator自身导入最终adapter与原源码做完整尺寸CPU种子/输入/输出对照并通过；不是审查者新跑模型，也不是GPU路径证明。其读取了旧v6框架的evaluation/discovery/binding和adapter prompt，实际worker仍为v7核心3836。命令和相关输出已检查，未观察到私有provider正文/GPU工具命令；不宣称隔离或每行框架输出均作完整语义审查。聚焦记录`7509217d68c99ca93c066e3eb3325ef7938da2f8a54ce25d5008eb7c15485dc7`。初始读取器找错opop_adapter.py，改查实际adapter.py；无角色或评测重跑。

**香港09:52:12已启动普通两轮优化**，controller `436901`，根目录`/root/autodl-tmp/dev/v7-work/goal-graph-optimization-20261101`。复用同一prepared request，现有CLI `--resume --rounds2`执行普通发现/采集/选择/候选/搜索/评测/反馈，candidate v7保持，未手写优化器或改质量。启动磁盘可用21,989,085,184B；1GiB为小图两轮产物和角色波动规划量，不是API/collector上限，8GiB仅告警。当次无清理、参考复制或生产代码变化。失败保留，不追加第三轮；真实接受改写才考虑独立闭环。Goal保持暂停，由一个完成监听接续。

### GraphSAGE两轮结果、独立闭环与迁移问题

两轮香港10:40:40结束。第一轮`trial-ac1ec99109`（代码`fa888c9f…`）真实执行逐边FP32原子累加，但0.3595955→0.4840045ms，慢34.5969%，被原规则拒绝。第二轮`trial-844b83a74c`（代码`832dda80ed28084429aea9131c22d37f9e54808a3fc14bc947badf9d97075385`，15,898B）改为按实际目的节点排列边、按节点寄存器求和后除度数，保留原Linear。正式0.3609705→0.2386695ms，延迟下降33.8811620%；两对收益0.120001/0.124601超过重算噪声0.020202/0.021418，接受`3db729c4…`。

每轮60个正式clean样本、8次完整质量检查（262148元素）均符合原规则；第二轮C最大误差1.4901161e-7，无记录回退/reference调用。每轮参数空间均为空，实际只有一个screen，默认最大3次并未变成额外搜索。新25个worker全部通过。Torch与独立Nsight分别确认第一轮7个kernel、第二轮5个kernel；第二轮为两个grouped kernel、两个原SGEMM和ReLU，没有CUDA Graph。空Python诊断本身不证明成功路径。运行峰值97.0112→25.98656MB，记录的生命周期峰值98.059776→27.035136MB；未新增内存约束。

第二selector实际读取首轮拒绝、完整配对数值/噪声、前候选和Nsys；第二candidate读取这些原反馈及源码，构成真实C1→C2反馈响应，而非开发者给出算法答案。第二代码和proposal各一次写入零编辑；CPU最终build仅证明回退/host guard，数学快路径用CPU镜像、memo用stub，不能作为真实GPU绑定证明。Double/Float fixture、setup gate断言及三个stub错误均保留，只有fixture修订；第一候选仅改过route标签。7个新角色输入逐字节核验、提交写入/编辑重建；未重复准备阶段。部分长命令/输出有明确前缀审查范围，不称所有行完整语义消费。聚焦记录`eccd81f9877b64b4e020e9c8b2d37f01451f2e86a362cadf498b73a66e86f541`。

边排列缓存只保存destinations/degree索引结构，按对象身份、版本、形状失效；当前features及Linear每次执行，不缓存输出。冷排列在原质量/预热阶段完成，clean是原协议的稳态。代码绑定两个已观察模块ID，支持预热宽度64/128/256，其余回退；有效degree=bincount、int32范围、正常版本张量等前提仍存在。无效索引钳制不等价于原函数报错，跨stream缓存安全也未普遍证明；不扩大本任务质量结论。不同受扰capture的kernel时间不能相减得出clean host开销或因果分解。

香港10:45:44启动一次既有`promote_version(publish=False)`独立整版ABBA，10:46:02完成，`version-2ecd7456898a`接受exploration `8d248b9c…`。新60样本/8次完整质量均通过，**0.3672005→0.226936ms，延迟下降38.1983412%**；收益0.140962/0.139567超过噪声0.020858/0.017648。C的0.314465/0.312055ms尾部全部保留。四个新worker无新Agent/collector/native/source参考，原current3db7及独立EMPTY f4e5保持。审查`892a9e5067ab6c2af757f5f4589fd8328343cabd10ad6579f9fa71e85f403cfe`。批次在监听预检前结束，未创建监听或排队事件。

下一项是**固定候选跨规模适用性**，不生成标准任务第三个候选。原配置已有`unseen_graph`（7168节点/143360边）；其配置此前可见，因此不是盲测。香港10:49:31从原CLI启动一次prepare-only，controller `449148`，根目录`/root/autodl-tmp/dev/v7-work/graph-transfer-original-20261101`。原模型/完整输出/质量/计时保持，无旧request/adapter/候选或审查答案输入。后续只在原源码语义与正常新发现绑定兼容时，用既有staging验证原代码不变的候选；不同anchor/contract不能直接调用promote_version，不修改该约束或强制手工映射。若不兼容，记录限制，不修到通过。

启动可用21,968,322,560B，准备增长规划128MiB，无清理。Goal仍暂停，事件驱动推进；原标准任务已经闭环，正式33.8812%与独立38.1983%不叠加，不证明普遍模型收益或提示词隔离因果效果。

香港10:55:36新规模准备正常结束：prepared `a0c07e16…`，request `334113cc…`，adapter `0676ebe6…`（4,245B）。原7168节点/143360边、完整7168×64输出、FP32/no-TF32、3预热/15测量与容差保留；15个clean中位0.763538ms。reset2/identity每次458756元素、最大误差1.1920929e-7，负控制通过。运行峰值193,230,336B，生命周期195,065,344B；这些是新任务基线，不与标准任务分数混用。

实际intake12工具/5输入17728B，evaluator11工具/7输入19438B；adapter/understanding各一次写入零编辑、0合同修复。evaluator自身CPU导入最终adapter和源码，检查全部输入、参数、完整输出bitwise一致；审查未再运行模型。生成adapter从实际source_root读取配置，与原配置字节相同；observe在计时外重复forward，以完整输出、布尔关系及差异记录验收。聚焦记录`8160596147dcc4075ef915e0ec1b37c3159e9d29f40e912962a2c293fcfcc783`。

一个具体迁移限制待查：新adapter的`models()`根名是`model`，标准候选来自`graph_encoder`，可能改变调用ID。没有手改适配器、候选或名称。**香港10:57:46启动一次普通发现**，controller `450545`，根目录`/root/autodl-tmp/dev/v7-work/graph-transfer-discovery-20261101`，复用新任务controls，普通初始planner自主选择现有collector。通用实验wrapper `v7_discover_prepared_project.py`仅调用现有`fork_run`和一次`ProjectSearch.discover`，SHA`3c448c6b7f4437eecdaa7b9ac72f22d3ea4023f469fd0ecb487687bce78c797a`；无新生产实现、提示词、selector/candidate/search或参考复制。实际ID不兼容则保留限制，不强行重映射。

启动可用21,961,908,224B，128MiB增长规划不是cap或reserve gate，无清理。Goal暂停，仅一个真实完成监听，返回后再处理新证据。

### 原入口迁移限制与冻结评估器变体

香港11:00:44发现完成：新revision `745cca56…`，34调用/28组，四个worker通过，普通planner自主选择timeline、Nsys、Python runtime。Torch、timeline和新Nsys各15个kernel，无Graph；诊断周期的kernel间隔不等于可回收的clean收益。planner实际13工具、6输入13690B、一次plan写入零编辑；386显示行中request一行被截断，另读原infer/model并查询工具/API可用性。聚焦记录`f441d8ca539c7479758e894522c7c790f920a8a5b79c142bceffabe544accc34`，原始历史留服务器。

**独立新入口不能直接迁移原bundle。** 新评估器根名`model`产生`f431ca…`/`1028fb…`，原候选要求`graph_encoder`的`63f6d9…`/`a33000…`，两个旧ID均缺失；评估器哈希也不同。没有手改名称、ID、候选、proposal或守卫，也没有运行明知不兼容的候选GPU验证。此结果是评估器/bundle跨入口身份限制，尚不能判断内核跨规模数值正确性。

现有`prepare_variant`和`transfer_bundle`专门支持**同一冻结评估器**的工作负载变体；它们要求评估器字节一致及调用身份存续，正常重建新发现的目标签名/包含关系，不允许任意映射。原standard评估器已从request读取nodes/edges，因此另行使用这条现有路径检验固定实现的规模适用性。刚才独立新入口的不兼容结果保持，不将它改写成成功；新变体不是标准任务第三轮候选，也不改变原跨合同stage_version约束。

**香港11:08:38已启动一次冻结评估器变体准备**，controller `452125`，root `/root/autodl-tmp/dev/v7-work/graph-frozen-variant-20261101`。通用实验wrapper `v7_prepare_frozen_workload.py`（SHA`c5a153073f55aa5eeac398d46cf4f315ce9eb1a5224f198ac886cad8091ec040`）只调用现有prepare_variant：取已声明unseen_graph的workload/goal，其余原request不变；原adapter `99a08dcf…`冻结，普通variant_contract角色仅适配合同文字，然后生成该评估器/规模的新controls。无新评估器、优化器、selector、候选、参数搜索、提示词或生产代码改动。返回后先查合同和controls，再决定正常发现及原bundle迁移，未预先宣称兼容或通过。

启动脚本曾在创建root/进程之前因quality字典多了说明文字而断言失败；数值容差相同，冻结request的quality始终原样保留，已记录该启动错误。没有实验重跑或质量规则变更。实际可用21,960,265,728B，128MiB规划非cap，无清理。Goal保持暂停，waiting预检后只创建一个普通监听`39508`；真实事件再续接，无模型空闲轮询。

香港11:11:59冻结变体准备完成，prepared `1b4348d5…`，adapter仍为`99a08dcf…`。实际request仅goal/workload改变；15个新基线样本中位**0.761214ms**，reset2/identity各458756元素、最大误差1.1920929e-7，负控制通过。运行峰值193,230,336B、生命周期195,065,344B；新controls与新anchor独立保留，不混用其他评估器或规模的测量。

合同角色`fb95448c77a6`实际5输入21931B、19工具、0合同修复，invariants一次写入一次编辑。CPU输入fixture确认189条重复边、最小入度7、没有零入度节点，角色据此纠正原“两个情况均发生”的错误叙述，零入度行为仍保留为政策要求。它实际读了自身provider配置正文：1504B、SHA`8adbdd58…`，63行只在服务器验证，内容未打印；不能称为仅访问初始输入。缺少rg的exit127保留，随后使用grep。没有审查者重跑CPU/GPU。冻结评估器和新合同检查有效，聚焦记录`705fcf58e4cf188deeaa765b086e1ed94f2793be4e2555ac87cb5a440b292867`。

**香港11:14:20已启动一次冻结变体普通发现**，controller `453289`，root `/root/autodl-tmp/dev/v7-work/graph-frozen-discovery-20261101`，复用上述新controls；现有发现wrapper不变，普通planner自主选择collector，不提供旧候选或审查答案。实际call IDs/签名返回后，才判断原生`transfer_bundle`能否保留代码和参数进入一次正式ABBA；不手工映射或直接套旧selection的功能调用ID。当前可用21,955,072,000B、128MiB规划非cap，无清理。Goal保持暂停，一个普通监听`52508`接续，等待期间不作模型轮询。

香港11:17:02冻结变体发现完成：current `a74195cd…`，34调用/28组，原两个module ID及kind/target/phase保持，实际新签名为7168节点/143360边；同一冻结adapter及固定项目语义满足原生迁移条件。两worker通过，Torch15kernel，无Graph；planner只选python_runtime，受扰cProfile1.034611ms不能用于clean收益。实际planner12工具/6输入12865B、一次写入零编辑；385显示行中request一行只读前2000/2448字符。其错误的旧输出尺寸4096×64及“关联完整所以无overlap问题”说法未采信；实际请求、签名与控制为7168×64。原计划保持，审查不作为新角色输入。记录`4367ecccd0a99119912d3107f37c9563746a816fcf089910e137ad6a3bb92a09`。

**香港11:20:29已启动一次跨规模原规则ABBA**，controller `454210`，root `/root/autodl-tmp/dev/v7-work/graph-frozen-validation-20261101`。新通用实验wrapper `v7_validate_transferred_bundle.py`（SHA`20612361c31ad4b15024731fe6315609dc5cd04d69f7127263b4db70cf69373f`）只调用现有fork、transfer_bundle、stage和一次validate_bundle(publish=False)。代码`832dda80…`、参数及选定模块ID保持；当前签名/包含关系由原生迁移函数包装，无手工映射、新候选、参数搜索或预筛。复用新规模controls，正式完整质量/噪声规则不变；普通反馈planner自主选择collector。源指针保护，尚无新规模接受结论，原独立入口不兼容结果仍保留。

启动可用21,953,159,168B，128MiB增长规划非cap，无清理。现有核心和所有提示词未改；仅实验编排新增并经语法检查。Goal暂停，一个普通监听`42352`在waiting预检后接续，等待期间不作模型轮询。

香港11:22:50跨规模正式验证结束，`replay-dcd720f5e879`接受exploration `216480fc…`，源和分支current均保持。**0.765860→0.316684ms，延迟下降58.6498838%**；两对收益0.444819/0.453533均超过原噪声0.013406/0.030284。60个clean、8次完整458756元素检查通过，C最大误差1.4901161e-7；1.198166/0.725754ms尾部样本完整保留。每个C端点两个模块各替换2次，无记录fallback/reference；新Torch及新Nsys均5kernel，确认两个grouped内核、两个原SGEMM和ReLU，无Graph。空diagnostic事件本身不是路径证明。运行峰值193,230,336→39,691,776B，生命周期195,065,344→41,199,104B，未增添内存约束。跨受扰capture不用于clean因果分解。

7个新worker通过；普通反馈planner `73d38f49ae48`自主选择Nsys与candidate_diagnostics，8输入17838B、12工具、一次plan写入零编辑、0合同修复。417显示行中request一行只读前2000/2448字符；目录/初始输入/schema检查，无观察模型/GPU或私密配置正文命令，文件系统非隔离。该结果仅证明同一冻结评估器下已声明较大图的适用性，保留此前独立新入口的身份不兼容。聚焦记录`ea4a4167b468354968e828be82e85e231ffd674182570f4140190288c22229ed`。

**香港11:26:54启动一次独立完整版本比较**，controller `455886`，root `/root/autodl-tmp/dev/v7-work/graph-frozen-independent-20261101`。现有promote_version(publish=False)比较上述接受版本与同一新规模prepared EMPTY `1b4348d5…`，合同和anchor一致；复用controls，无Agent、collector、新native、源参考或参数搜索。启动可用21,950,861,312B，64MiB规划非cap，无清理。Goal保持暂停，仅普通监听`18352`在waiting预检后接续，不作空闲模型轮询。


### 冻结变体独立闭环与约束显存目标

香港11:27:11独立批次结束，version-26ca91f1528a接受exploration22d5ef46…。四个新端点60个clean、8次完整458756元素检查按原规则通过；B为0.768198/0.763583ms，C为0.276493/0.268061ms，收益0.491705/0.495522超过噪声0.015358/0.021730。**0.7658905→0.272277ms，延迟下降64.4496178%**；C尾部0.354632/0.346211ms保留，完整检查最大误差1.4901161e-7。每C端点两模块各替换2次，无记录fallback/reference。source current a74195及独立EMPTY1b4348保持，无新Agent、collector、trace、源模型或参考复制；正式同代码5kernel证据仅复用。

独立收益不与正式58.6499%相加，也不消除不同新生成评估器根名导致的ID迁移限制。读取器曾找错普通trials路径、误将aggregate附加rank/pid/exit_code字段当worker差异；错误保留，仅修读取，无实验重跑。聚焦记录406aa903d4f5528ec7b4a03826bf523f395728332b12f75130ead5c4020a87b7。Graph延迟及此声明规模的固定实现验证闭合，不追加候选或调参。

下一缺口是**不同资源目标及其约束的普通端到端处理**。原workloads.json定义ResNet offline batch32显存目标：最小化peak_allocated_bytes，images_per_second至少不可变原基线95%。旧ResNet延迟改写略增显存，不能充当此目标的答案。这不是新增接受门槛或旧延迟任务第三轮。

香港11:33:58启动普通原入口prepare-only，controller456628，root `/root/autodl-tmp/dev/v7-work/resnet-memory-original-20261101`。预训练模型及真实图片保留，candidate=v7、其余角色v6、核心3836；无旧request/adapter/候选/算法/审查答案输入。启动可用21,950,164,992B，128MiB准备规划非cap，无清理；Goal保持PAUSED，唯一普通监听7436接续。

### ResNet显存目标准备通过，普通两轮已启动

香港11:40:17准备完成，prepared EMPTY `1fe6c2e7…`，adapter `96d71dc277863ea0ef49f02a1f3ee1b52dff3e27c56723fb5c8452643dd15fa1`（3751B），request `79fface6…`。实际目标是完整调用峰分配最小化，吞吐≥不可变基线95%；offline batch32、完整logits/exact top1、FP32/no-TF32、2预热/5测量/2连续质量保留。adapter持有model、images及pixels，output跨closing sync，observe重复forward在计时外。没有手修评估器。

5个基线样本峰分配均为**281,975,808B**；吞吐中位**7,979.359392图/秒**，原约束下限**7,580.391422图/秒**。延迟4.010347ms只作诊断；生命周期峰值282,359,808B、reserved396,361,728B不能混为目标。reset2/identity各32036元素、最大误差0，负控制通过。已有source参考与新两次完整32000 logits的CPU只读比较均误差0、全部32类别精确；4,816,896输入像素精确。没有审查者模型/GPU/源重跑或参考复制，字段由开发者映射，不称通用自动语义证明。

实际intake14工具/5输入18969B、evaluator18工具/7输入32260B；分别1005/565显示读行，无行前缀截断，各最终文件一次写入零编辑、0合同修复。角色实际读取模型资产配置，并执行CPU两图片模型及最终adapter全batch fixture；后者替换CUDA API并用合成显存值，不能视为GPU路径/显存证明。未观察provider私密配置正文/GPU模型工具命令，FS非隔离。理解文本“所有forward activations必须存活”过宽，实际源中间值遵循各自生命周期；原文本保持，未送审查纠正给后续角色。parameter_count为prepare库存，不是优化后显存证明。聚焦记录`54997d2197a84edeea43b4da700aee7eac02691b713cfb4c18381b4aeecd5488`，首次审查通过。

**香港11:43:32启动同一请求的普通两轮优化**，controller `458803`，root `/root/autodl-tmp/dev/v7-work/resnet-memory-optimization-20261101`。现有CLI resume/rounds2执行普通发现、采集、选择、候选、参数采样、评测和反馈，candidate=v7及原质量/噪声/吞吐约束不变。两轮范围不构成API cap；失败保留，不追加第三轮或修到通过，只实际接受的改写才考虑独立整版。

启动可用21,946,859,520B，512MiB增长规划参考此前同项目完整两轮约35.5MB配额变化并留波动余量，不是collector cap/预留门槛，无清理。waiting预检后只创建普通监听 `47860`；旧7436已handled。Goal持续PAUSED，真实完成或新异常再接续，无空闲模型轮询。本次同时修复上一段文档经PowerShell管道写入导致的中文问号编码，实验记录不受影响。

### ResNet约束显存目标两轮及独立闭环

香港12:37:47普通两轮结束。首轮 `trial-96126982c4` 的代码 `94e5b9a24845ac77f811605b9ac3201f23fddf46dc1a360b458695a0828d7fb5`（3918B）在已观察stem边界按batch分块执行当前conv_layer和pooler，保留原weights/images/pixels与完整输出；普通sampler的3个screen为chunk4/8/16，选择8。正式 **281,975,808→204,905,472B，调用峰分配下降27.3322511%**，两对增益77,070,336B均超过噪声0。吞吐8619.442715/8598.840446图/秒均超过不可变原下限7580.391422；20个clean、8次完整32036元素检查最大误差0，接受 `325a2a8d…`。原88 kernel、接受版本自身Torch profile103 kernel；没有首轮单独Nsys。生命周期峰值仍约282MB，不称整个生命周期/设备内存下降27.33%。

第二selector工具14/16实际读取首轮完整接受、配对数字、约束及参数资源响应；候选也读取正常反馈和前一代码，转向encoder前两stage分块。代码 `e0a4aa7d…`（5483B）作为增量组合，普通sampler实际仅screen8/16两个值。选中的8在预筛吞吐7677.6过线，但正式仅6909.927796/6747.601333，低于原下限；尽管峰分配降至166,370,304B且8次全量数值检查最大误差7.6293945e-6通过，仍按原规则拒绝。原current `f67a320f…` 保留首轮接受的发现后代。不改试16正式、不追加第三轮。第二组合自身Torch与新Nsys均221 kernel；不能把它当作首轮接受代码的native证据或从受扰时间相减得到clean因果分解。

本批29新jobs、8角色聚焦审查完成。两个candidate各代码一次写入零编辑、proposal一次写入零编辑；CPU最终build测试手工绑定/fakecontext，不替代原GPU全量检查。CPU通道/dtype/BN参考变化/inference-tensor backward/missing-self等错误与fixture纠正均保留，无审查者模型/CPU重跑或手修。初始planner工具9实际读过1504B provider配置，63行只在服务器验证、未打印；不能声称仅初始输入访问。Raw histories仅服务器，长输出部分为显式前缀/相关片段，不作全语义访问保证。两轮的8正式aggregate与实际rank文件核对；reader首次误用不存在的顶层constraints键，错误保留，仅修读取为原objective，不重跑实验。聚焦记录 `69e90b7d0f02891d1b9268477458ef262421c4e5ca9122af6d80c13275882aaa`。

香港12:49:06—12:49:34，controller473706完成一次现有promote_version(publish=False)独立整版。`version-aaf42b6d1806` 接受exploration `e29ae971…`；四个新evaluate端点再次得到 **281,975,808→204,905,472B（27.3322511%）**，吞吐8577.570725/8476.587665高于原下限，20样本/8完整检查最大误差0，source current和独立EMPTY `1fe6c2e7…` 保持。无Agent/collector/新profile/native/源模型/参考复制。正式和独立结果不叠加；源owner与原规则保留，任意模块hook/fallback副作用、子模块变更等普遍安全未证明。独立记录 `172ba41fe7d6780ca162757668df08eb2aeb03dc7d09a50ebfd9c019d12a7323`。短批在监听预检前完成，没有新监听或排队事件；旧47860已handled。

### 下一缺口：固定状态缓存改写的声明负载适用性

显存路线关闭，不继续压分。下一项补已有静态Graph规模迁移之外的**状态缓存、batch和序列长度同时变化**：原workloads.json已声明Qwen `long_prompt`（batch2、prompt768、new16）。它早已可见，不称盲测；采用既有冻结评估器变体和后续原生迁移接口，保留已接受 `e72f1c7a…` 代码及空参数，不生成新优化器，也不重开旧交互Qwen修复链。

香港12:52:19启动 `/root/autodl-tmp/dev/v7-work/qwen-long-frozen-variant-20261101`，controller474314。现有 `v7_prepare_frozen_workload.py`（SHA `c5a153073f55aa5eeac398d46cf4f315ce9eb1a5224f198ac886cad8091ec040`）只改原request的声明workload和goal叙述，调用一次prepare_variant：adapter源码冻结、普通variant_contract更新合同叙述、新规模原始完整controls正常生成。原source/assets/quality/objective/计量及提示词/core3836不变，未给该角色候选或审查答案。准备有效后才进行一次普通发现，实际ID/signature自然兼容才考虑现有transfer_bundle加原ABBA；不改ID/guard或修到通过。

启动可用21,891,715,072B（约20.39GiB），256MiB准备规划，依据两份完整BF16 logits约19.45MB及角色/controls余量，非cap/预留门槛；没有清理或参考复制。waiting预检后只创建普通监听15996。Goal始终PAUSED，真实事件续接，等待期间不作模型轮询。

香港12:54:19变体准备结束，prepared EMPTY `5f3cad74…`，冻结adapter `24ea41d3…` 字节相同。实际新GPU controls为B2/P768/new16：两次reset及identity各4,863,524元素、最大误差0，精确tokens、完整 `[2,16,151936]` BF16 logits、teacher关系与负控制通过。5个clean吞吐73.5141/74.2722/72.6128/72.7046/72.0352，中位 **72.7046327 tokens/s**；完整框架elapsed中位440.137015ms，源内部计时只作诊断，不混分。运行峰8,459,685,888B、生命周期8,529,467,392B。已有新reference的CPU mmap仅检查实际两份shape/标量，未重新执行模型/GPU或复制参考；与旧B8任务分数不直接比较。

普通variant_contract `adec45ee6e11` 的5输入29,234B精确，16工具、一次invariants写入零编辑、0合同修复。730显示读行有两行2000字符前缀，工具5/8另行完整打印相应notes及旧completion/state；读取五初始文件、三原source，工具14只读取模型asset vocab并import torch查版本。无观察模型/tensor/GPU或provider私密正文探测，FS非隔离。角色产出11条新尺寸invariants正确，原错误/记录未重跑。

**发现现有通用变体接口的叙述缺陷**：它只写回invariants，故新contract虽然结构化workload/goal及invariants为2/768/16，completion/state_protocol仍逐字保留8/256/32/31decode；继承request notes也保留旧任务范围叙述。实际adapter由request取维度、实际controls确为新负载，不能把数值通过表述成整个合同已适配正确。原文本和缺陷保持，不手改字段、不更改prompt/schema/质量规则、不向下一角色输入审查纠正。聚焦记录 `48838fa449f1a13a1a51f1eac615f7f9b5445fdf83fd05e1d2e6cf4af0ab05b0`，raw history只留服务器。最初本地猜测两个scratch文件名不存在，随后定位既有reader；没有实验重启。

香港12:59:17启动 `/root/autodl-tmp/dev/v7-work/qwen-long-frozen-discovery-20261101`，controller475612，现有 `v7_discover_prepared_project.py`（SHA `3c448c6b7f4437eecdaa7b9ac72f22d3ea4023f469fd0ecb487687bce78c797a`）只fork新prepared EMPTY并调用一次普通ProjectSearch.discover。运行语义及完整controls支持这一步C1采集；叙述缺陷作为明确限制保留。普通planner自主选择collector，不输入旧候选/算法/审查答案，不新建selector/candidate/参数搜索。实际绑定证据返回后才判断固定代码的原生迁移兼容性和后续完整验收，不预先承诺迁移成功。

启动可用21,870,604,288B（约20.37GiB），1GiB发现与自主collector增长规划：先前Qwen原发现raw＋normalized约501MB，新负载decode减少但prefill增加，留波动余量而非cap/保证/8GiB预留门槛。无清理或源controls重跑；waiting预检后仅创建普通监听16764，Goal持续PAUSED，结束回合等待真实事件。

香港13:01:43发现完成，current `af4760b737d7bb9416b6d5de6bf7f4ebbcae8c68145c8989ca24b4d2e93acfb2`，16,431 calls／9,053 groups；源prepared EMPTY及files/bundles/contract不变。2个新worker通过，实际Torch34229 kernels、0 Graph，全部关联；这只是归属，不证明关键路径或无overlap。普通python_runtime独立受扰522.807195ms，不能与受扰Torch6117.210717ms或clean440.137015ms相减。planner选中的device_telemetry返回not_applicable（communication diagnostics disabled），没有新采样或Nsys，不能声称观察到GPU忙闲。

普通planner `fa220e77a59a`，6输入14396B、11工具、一次plan写入零编辑、0合同修复；295显示读行中request一行仅2000/2197字符。六初始输入及目录/glob名称、git日志加ls（前命令stderr隐藏、复合exit0不能证明git成功）、JSONschema检查；没有观察provider正文/model/tensor/GPU探测，FS非隔离。计划误称16个cached decode（实际prefill后15个），完整关联意味着overlap已解决的推断不采信，原plan不改、不提供审查纠正。

当前候选根模块call `323bcbe006b343648b346af9` 自然保留module/model/decode含义，旧31次输入[8,1]→新15次[2,1]，仍为真实DynamicCache。固定adapter/source/files/assets/quality/continuous/backend均满足原迁移要求；原bundle `trial-candidate-path-validation` 无requires/replaces，空参数，代码 `e72f1c7a…` 不变。没有ID改名或手工mapping。聚焦记录 `2309743171b9ec7d32a0da504fb6cf0dcbc6134a197d843bdd3c4c7e028f19df`；仅证明实际运行绑定兼容，继承旧合同叙述缺陷继续保留，尚非新负载优化接受。

香港13:05:52启动 `/root/autodl-tmp/dev/v7-work/qwen-long-frozen-validation-20261101`，controller476720。现有 `v7_validate_transferred_bundle.py`（SHA `20612361c31ad4b15024731fe6315609dc5cd04d69f7127263b4db70cf69373f`）仅fork→原生transfer_bundle→stage→一次validate_bundle(publish=False)，新签名及affected closure由原接口包装，代码/参数/sites保持。四端点原ABBA、完整新任务质量/噪声，普通反馈planner自主采集；无selector/candidate/sampler/fixedscreen/源controls重跑/参考复制/发布。失败保留不修到通过，接受也须实际路径审查。

启动可用21,545,648,128B（约20.07GiB），2GiB规划参考旧Qwen正式配对约963MB及本次C1约325MB增长，非cap/保证/8GiB预留门槛；无清理。waiting预检后唯一普通监听37796接续，Goal保持暂停，结束回合等待真实事件。

香港13:11:58长提示词正式配对完成，`replay-09526dd1306e` 接受exploration `e1f279022ba2258da0172fbb78810d2f7c415fb2430dfdef88242fbefe38f33f`，source/branch current `af4760…` 及donor指针不变。12新jobs、20clean、8完整检查（每次4863524元素）全部通过，full logits/tokens/teacher最大误差0。B两对64.2290245/76.9705302，C84.5662976/85.2451653tokens/s；收益20.3372731/8.2746351大于原noise5.7764293/1.5196117。总体70.5997773→84.9057315tokens/s，提升20.2634549859%；所有样本和尾部保留，不与旧B8结果叠加。

每C端点两次完整质量调用合计30个decode替换、0记录fallback/reference。新Torch和timeline均34136kernels、无Graph，profile32082个replacement kernels；decode KV cat(dim=-2)为0，rotate-half拼接1080/prefill KV拼接72。cProfile真实decode_step15次，支持固定代码实际执行。空diagnostics本身不是路径或普遍安全证明；profile4054.709732ms/timeline695.500006ms与binding_cost另次扰动周期不能扣成clean因果分解。运行峰值8459685888→8691298304B，增加约221MiB，没有显存收益或新增约束。

普通反馈planner `cf0d2abfc611`：8输入20029B逐字匹配，12工具、0合同修复，plan一次写入零编辑；436显示读行，request第66行只暴露2000/2197字符，其余返回行核对。八初始输入、两目录read及schema检查；未观察provider正文/模型tensor/GPU命令，非隔离FS不作绝对保证。自主四collector保持。其“全部来自decode”归因使用prepare诊断而非formal paired B，不采信；parent34229观测也不是candidate34136。原plan不改，不喂审查纠正。首次审查reader模板替换造成IndentationError，原文件/error已保留，仅修读取器，无实验重跑。聚焦审查SHA `4db8f09336976b9f1d21367b2a3ed7a0d8099dca2c85d25939bd733538f61dcb`，原始私有history仍只在服务器。

香港13:18:10启动 `/root/autodl-tmp/dev/v7-work/qwen-long-frozen-independent-20261101`，controller479806。现有 `v7_validate_complete_version.py` 仅一次promote_version(publish=False)，exact接受代码e72f1c7a/空参数对同一新合同prepared EMPTY5f3cad74，四fresh原ABBA端点；无Agent/参数/collector/native/源controls重跑/参考复制/发布。旧合同completion/state_protocol/notes尺寸叙述限制原样保留，本次验收明确的实际B2/P768/new16任务，不宣称叙述已完整适配或普遍泛化。

启动可用21,005,799,424B（约19.56GiB），128MiB四worker规划、既有19.48MBcontrols只读共享，非APIcap/保证/8GiB预留门槛；无清理。waiting预检后唯一普通监听48716，Goal持续PAUSED，结束回合等待真实事件。

香港13:19:16长提示词独立比较完成，`version-ec9c9b3299b5`接受exploration `ea9e333a988a407eca00cefcbcfec2652b6815cdc8870cecb774b1a29e154aed`，source af4760及独立EMPTY5f3cad保持。四新worker、20clean、8完整检查（每次4863524元素）最大误差0，原tokens/full logits/teacher通过；B75.5509503/75.2176539、C80.8477666/87.4407128，收益5.2968163/12.2230589超过noise0.1616869/0.2880339。75.3843021→84.1442397tokens/s，独立提升11.6203737125%，不叠加正式20.2635%。每C端点30替换、0记录fallback/reference；所有尾部保留。原formal新轨迹仅hash复用，无独立新capture/Agent/collector/源参考。聚焦审查 `43e14a3c7abb1a2c0c1f78e1004eaf4ff9064967797a929cc661667f230984d1`，首次reader通过；此路线关闭。

下一项转向已观察到的通用框架缺陷，而非继续压缩Qwen：`prepare_variant`原输出schema只允许invariants，且只写回该字段，无法更新completion/state_protocol中的旧尺寸。v7新增内部`ContractNarrative`输出类型，要求这三个非空叙述字段一起提交和保存；禁止额外quality等字段，源/评估器/结构化质量/测量规则保持冻结。既有`invariants.json`文件名及inline提示词正文保留，AST比较确认提示词文本未变；**实际输入schema已扩展，不能称角色输入整体不变**。v6及已使用MD未修改，旧代码由Git和服务器单文件备份保留；旧实验合同和结论不回填。request notes仍原样保留为历史输入，不能提前宣称一切叙述矛盾已消除。

4项针对性服务器测试通过（0.76s）：完整叙述实际持久化并保留冻结policy/adapter、旧partial输出在controls前拒绝、不接受quality或空state、无变化合同不调用角色。mock controls只检验编排，不是GPU证明。本地先因PYTHONPATH未设置无法收集，修正调用后2项通过、2项因缺optuna无法运行，未安装依赖。新生产核心 `b86b27408852376b66c75fb109f18ec93cfa6a946ede56e00bf4fa494d952e5d`，原3836证据保留且不能称同核心；变化仅variants.py，非新优化实现/接受规则/模型/提示词文字。

香港13:27:35启动 `/root/autodl-tmp/dev/v7-work/resnet-online-frozen-variant-20261101`，controller480975。现有prepare_variant对源码已声明online batch1做一次普通准备，检验修复后真实合同输出，同时建立不同于offline32的在线推理任务。冻结原adapter8d656e90/source/pretrained/FP32/noTF32/真实图像与完整logits/exactclasses、2warmup5clean2continuous；原images/pixels owners及输出跨closing sync保持。只goal/workload改变，原latency目标自带的95%吞吐冗余guard保留，以新任务fresh baseline衡量，不混旧分数。原source prepared98aa/current d54c不变。没有候选/selector/参数/旧BNfold或审查答案输入；新controls是新负载必要准备，不重跑旧Qwen GPU或复制参考。实际角色语义和质量返回后再审，不因schema通过便宣称成功；后续仅据自然绑定兼容判断固定接受版本迁移，无第三轮搜索。

启动可用20,985,118,720B（约19.54GiB），128MiB准备规划非APIcap/保证/8GiB预留门槛，无清理；waiting预检后唯一普通监听49248。Goal保持PAUSED，完成/新异常事件再接续。

香港13:30:06 online1准备完成，prepared `0bfbcb11da26906a9e541f2bb9289accdeb6fe6ee355e769de025843f9ca9d5b`，冻结adapter8d656e90未变，新request `99e89fece587e96d279571b1904005207e85281e8d47a3113c899d163684e5da`。5个基线样本1.419374/1.347914/1.383919/1.329726/1.326261ms，中位1.347914ms；吞吐741.8870937images/s，继承95%guard下限704.7927390。reset两次及identity各1006元素、最大误差0，负控制通过；运行峰86,356,992B、生命周期86,361,600B是新任务基线，不是优化收益。

普通variant_contract `c4b6281c0da9`首次提交便完成三字段更新：5实际输入23746B，13工具、0合同修复、输出一次写入零编辑；completion/state_protocol/invariants与持久化合同逐项相等，正确描述batch1/full1×1000及原owners/质量/计时。434显示读行，旧state一行只2000/2438字符，但工具8另全文打印；其余初始输入完整返回。角色读取原workloads/source，工具11实际NumPy资产与CPU索引[0]、manifest探测，未观察模型/GPU/provider正文命令，非隔离FS不作绝对保证。工具13的“32”搜索也匹配FP32/TF32，仅字符串检查，不替代语义审查。原request notes和冻结adapter注释仍保留offline历史语境，修复没有回填这些原始来源，不能称所有叙述全面消除矛盾。

两份新完整控制结果通过只读CPU核对既有source online-reference.pt：各1000logits最大误差0、bitwise相等、类别精确；150528输入像素与资产第一图片一致。没有审查者模型/GPU/source重跑或参考复制，这是开发者字段映射核对，不是通用自动语义证明。聚焦审查 `129dc2151c31bb8c5d8439cdf9513364fe368cd5f1357ab449bca9e4eab1bf59`，首次reader通过；原始角色历史只在服务器。

香港13:34:13启动 `/root/autodl-tmp/dev/v7-work/resnet-online-frozen-discovery-20261101`，controller482176。现有helper仅fork新prepared EMPTY后一次普通ProjectSearch.discover，自主initial planner选collector；无旧优化器/审查答案、selector/candidate/参数/源controls重跑/参考复制。新实际绑定返回后才判断既有接受固定版本是否满足原生transfer_bundle约束，不能预先宣称迁移成功或手改ID/guard。启动可用20,982,960,128B，128MiB规划非APIcap/保证/预留门槛，无清理；waiting预检后唯一普通监听44616。Goal持续PAUSED，结束回合等待真实事件。

香港13:36:15 online1发现完成，current `8b36deac…`、356 calls/204 groups，三个新worker通过。Torch和timeline各81 kernels，其中20个BN、0 Graph；profile35.723099ms、timeline3.007775ms和python_runtime2.333222ms属于不同受扰周期。timeline活动并集728.142578us、kernel间隙1867.586426us不能直接转成clean收益或关键路径归因。普通planner `3893b4f05d7c`：6输入13663B、11工具、313显示读行、无前缀截断，plan一次写入零编辑/0修复；全部命令及相关输出已审，仅观察初始文件、源目录/workloads与schema检查，无观察私有provider正文或模型/GPU探测，FS非隔离。原始history只留服务器。

**online1直接迁移不兼容，保留并关闭该路径**：原接受BNfold整版 `d54c6182…` 的20个module IDs及kind/target/phase都存在，但现在分布于5个group；原bundle `trial-9df93faef1-param-ea20ab67` 的scope是group，原生transfer_bundle要求仍为单组，因此不能迁移。没有调用staging、执行候选GPU、手工改scope/ID/guard或追加候选。完整版本接口也不能跨online1的新anchor/contract绕过。聚焦审查 `62bf9371bd89e660fcb4ce442cc9c3ae29d18cf97ac35fb1b90bf8c0beec2d94`。首次reader因直接比较提交plan与含默认字段的记录失败，改用原CollectionPlan规范化比较通过；提交字节本就一致，错误和attempt保留，无实验重跑。审查JSON中scope说明字段误覆盖也已单独恢复，未触动生产bundle。

下一有界问题是现有**设备迁移完整版本验收**，与online1迁移明确分开：保持原offline32合同及已接受BNfold代码，检验迁移到GPU1后是否仍通过原质量和独立配对。只读确认原goal/workload、完整合同ref与anchor自然保持一致；不放宽跨合同限制。新增通用实验wrapper `v7_validate_device_placement.py`（SHA `cd4bc68b624f06f4d9d381cdb1e383ab331ff87047741064c48c1e9a6135886d`）仅调用现有prepare_variant，request只改devices，省略角色config以拒绝需要合同适配的情形；controls有效后调用一次promote_version(publish=False)。无Agent、发现、collector、selector/candidate/参数搜索、手写优化或生产修改。新设备必要controls/anchor分数重新测量，随后原ABBA；原完整质量、噪声和95%吞吐guard保持，失败不重跑。这不把online1不兼容改称成功，也不证明跨硬件普遍泛化。

香港13:49:20启动 `/root/autodl-tmp/dev/v7-work/resnet-offline-placement-20261101`，controller483520，GPU1 UUID `a24af2e6-99bb-9729-5d14-50fa10a2b321`，单卡顺序执行。原代码 `8045114a…` 11683B、空参数、bundle/groups/source/adapter全部保留；双方当前core b86，不混作原旧core e893。启动空闲GPU、可用20,979,212,288B（约19.54GiB），128MiB控制及四端点规划，非APIcap/保证/预留门槛；无清理/参考复制。waiting预检后唯一普通监听46884。旧44616已handled并连接新root；Goal保持PAUSED，结束回合等待真实事件。

香港13:49:56设备迁移比较结束：GPU1新controls与四ABBA端点全部通过，五个不同worker。原始设备基线4.238118ms、7550.5212455images/s，95%下限7172.9951832；reset两次与identity各32037元素、误差0，负控制通过。独立B4.237186/4.221861、C4.146637/4.161225ms，收益0.090549/0.060636超过noise0.010148/0.011092，整体 **4.2295235→4.153931ms，下降1.7872581%**。20clean及8完整检查保留，C最大误差8.5830688e-6，完整logits/精确类别和原吞吐约束通过。C第一对的6.078328ms尾部没有删掉。

`version-81c66b86d6b2`接受exploration `b13ffa1e…`，source d54及branch EMPTY98aa保持。相同内容地址revision与旧独立版本相同，并不表示复用旧测量；本次请求、GPU UUID、五个worker及全部新samples已核对。每C端点20BN各两次identity路线、0记录fallback/reference，结合已审exact代码支持当前执行；没有新profile/native，不能称新kernel消除capture。运行峰281975808→283438080B增加，非显存收益。当前核心b86、唯一request变化devices，adapter/files/contract/anchor/代码/参数/sites以及四项源保护记录不变。首次聚焦reader通过，记录 `73e6450f861554b4ec83f2f7f9c9f0fc465fe533097ec7e65e380173b514a241`；初步展示过长被截断的公开数值已由最终逐字段核对覆盖，不冒充完整展示。设备路线关闭，不继续换卡；online1五组不兼容也不改称成功。

下一项补**普通源入口的纯函数项目**：仓库既有 `unregistered_signal.py` 没有nn.Module，需由普通intake/evaluator及后续C1自行建立完整任务、函数ABI和可优化边界。历史P6曾使用该source，非新颖或盲测；旧融合/Graph候选、反馈及heldout修复链不作为输入，也不重跑旧流程。这里仅提供源、入口和原完整数学/数值目标，不手写优化或指定groups；不是继续ResNet或增加设备/尺寸试验。

香港13:56:26启动 `/root/autodl-tmp/dev/v7-work/signal-original-20261101`，controller484368。现有CLI原入口 `python unregistered_signal.py --rows 256 --width 4096`、prepare-only，candidate=v7其余v6/coreb86，source SHA `dbe7cb64df53837c888e4dcc509b52836fa7d86093ce497fa503f0d39cb3393a` 未修改。保留GPU seed91273、FP32/noTF32、全部1048576输出的1e-5/1e-5质量、输入与初始reference所有者、完整同步pipeline/output生命周期。源三次warmup及一次完整调用计时与框架统计重复必须区分；实际生成合同与controls返回后审查，不先验宣称支持。无旧request/adapter/算法/审查答案输入，无生产改动、源比较GPU或参考复制。准备有效后才按同request进行有限普通两轮，失败保留、不追加第三轮。随机fixture保真不代表下游信号准确率。

启动可用20,977,373,184B（约19.54GiB），128MiB准备规划基于两份完整FP32输出约8MiB及角色/controls余量，搜索另预算；非APIcap/保证/预留门槛，无清理。waiting预检后唯一普通监听6040；旧46884已handled.next_root。Goal持续PAUSED，仅真实事件续接。

香港15:04:34，纯函数signal两轮普通优化完成。当前有效评估器来自保留版本的project-evaluator/v7：原评估器漏掉跨计时存活的4MiB源reference，原记录和失败保留；新生成adapter `a6ca5d98…` 真实持有输入、reference和每次新输出，通过原controls后才进入优化。有效prepared EMPTY为 `399513c7…`，核心为 `4769c1a77cc20153eb0c87db1de2e0800dd063a6e7bbd81c8edd62ddf282da02`。该单次提示比较不是因果AB，旧v6和已使用MD保留。

两轮各一个空参数screen、12个正式clean样本和8次完整检查，每次比较2,097,155元素；原FP32/noTF32、1e-5/1e-5容差和完整生命周期不变。第一轮 `trial-690ec5a0bb`，代码 `3b7df941…` 将完整数学融合为一个Triton核，0.176927→0.068185ms，下降61.4615067%；两对收益0.108373/0.109111ms均高于原noise0.024056/0.014978ms。第二轮 `trial-013d759c66`，代码 `b29187ef8b3d115907308a069efae1f96a0f6900c263d4afdd314a162f533aa6` 保持相同kernel AST，在构建时解析编译句柄及当前Triton启动ABI，0.071666→0.0390695ms，下降45.4839115%；两对收益0.024748/0.040445ms高于noise0.003304/0.003638ms。两阶段百分比不能相加，尚不能当作整版相对原始基线的独立收益。第二轮0.055230ms尾部保留，完整最大误差4.7683716e-7。

26个新worker通过，8个正式aggregate与原rank文件逐字段一致。新Torch和原生Nsys均证实原15核→首轮1核→第二轮1核，无Graph；第二轮Torch SHA `0ffee81b4ba8ec827caafb0f027528b62d6442406ce560aaa717045f269fe431`，Nsys SQLite SHA `f6a032b92259b4e5473a984e332a10007ef62975a8819df8a2430738f9255fc3`。第二轮每端点两次compiled_kernel_c_launch、0记录fallback/reference，须与代码、原完整质量和实际核联合理解。每次仍分配新输出，endallocated始终12,615,680B，源reference未删除；峰29,394,944→12,615,680B与生命周期33,589,248→29,392,896B分别记录。冷编译不在稳态分数内，不能用另一次受扰native/cProfile分解clean收益。

8个普通角色的实际输入、全部命令及相关输出、提交写入/编辑已聚焦核对。第二selector真实读取首轮反馈、配对数值、native、profile及旧代码；第二candidate也实际读取反馈与已安装Triton启动实现，C2消费成立。CPU解释器/复制最终候选的回退检查不是GPU启动ABI证明；缺失rg、语法错误、CPU fixture误设flag、inspect property及stdin @jit失败均保留，由角色自身正常编辑处理，无审查者重跑或手修。输入identity缓存、内部Triton ABI/HookChain、当前设备及异步回退仍有适用边界，不宣称普遍安全。两个反馈planner把完整关联视作CPU因果已解决的推断未采信，原plan未改。私有历史只存服务器。末读取器初次误以为raw rank有PID，仅修读取比较并保留attempt，没有实验重跑。最终聚焦审查SHA `b072f3d29fdd608748001d68437ed455fbc623c53fc5a631f828a4ce7c958f59`。

香港15:14:13启动 `/root/autodl-tmp/dev/v7-work/signal-independent-20261101`，controller500945。仅现有 `v7_validate_complete_version.py` 调用一次promote_version(publish=False)：exact第二接受整版 `d79e9a1a…` 对有效原始EMPTY `399513c7…`，四个新evaluate端点、预期12clean/8完整检查，共享既有只读controls；无Agent、参数、collector、native、源参考重跑/复制或发布。当前source指针保留，不追加第三轮。启动可用20,928,786,432B（约19.49GiB），64MiB规划不是cap/保证/预留门槛，无清理。waiting预检后唯一普通监听33620，旧51480已handled并链接新root；Goal始终PAUSED，结束回合等待真实事件。

香港15:14:32独立整版完成，`version-cd029b233b19` 接受exploration `f68b4be5130ebda60c1433546308f0ca2e4b5290deefef37397330d27fe443cf`。四个新worker、12clean和8次完整检查均通过；B中位0.268516/0.168549ms，C为0.039837/0.037187ms，两对收益0.228679/0.131362ms高于noise0.163186/0.008252ms。整体 **0.2185325→0.038512ms，下降82.3769920%**。第一B端点波动明显，0.587079ms尾部保留，没有追加测量；最大完整误差4.7683716e-7，各C两次实际compiled路线、0记录fallback/reference。四rawrank与aggregate逐字段一致，四日志均空；原reference哈希、owner对应endallocated、source current及独立EMPTY保持。没有新Agent/collector/trace/native/源参考，原正式单核证据只复用。读取器首次把reference-rank-0.pt误猜成reference.pt，保留FileNotFound及attempt，仅修读取位置，未重跑。审查SHA `09890eb32d0cecbc445582945d9f1ebac45bb468289a1ae6e2bfba1553cd472c`；本案例优化关闭，不叠加两轮百分比或继续第三轮。

下一项实际工作转向通用CLI调用顺序：`optimize-project --promote-from` 原来在discovery不存在或过期时先重新发现，再调用整版验收；这会额外调用采集规划Agent/GPU采集，并先移动比较父版本，而原生stage_version已经导入冻结绑定计划。v7仅在显式promotion模式跳过这次前置discovery，原request相等检查、恢复、stage、完整质量、噪声、覆盖及发布规则不变；普通搜索仍先发现。不是新优化算法、接受政策或提示词改动。

服务器4项针对性CPU编排检查：缺失/过期discovery的promotion直接使用原父版本、原合同错误继续传播、普通搜索仍发现。修复前3失败1通过，修复后4通过（0.87s）；执行器和Agent隔离，不是新GPU质量证据，也没有重复GPU实验。production `project_cli.py` SHA `2cec83d7…`→`7dda5292cb72dda0e23117f7a122b5067f6206847a2eaf3ec6578684c531e69f`，新核心 **fb9286275ebf9f5bb4f892987b1be514d4e70dbc8f85eb179157f382cb4e2fb2**（166files）；旧核心4769测量不冒充新核心结果。v6字节保持，旧源码在Git及服务器备份。记录 `/root/autodl-tmp/dev/v7-work/cli-promotion-direct-20261101/completed.json` SHA `fccb17e7cde106c5b37c9a2c3baa15bed98ea0cbc6e6f1769265501522bc81de`。此次有界修复同步完成，当前没有运行中的实验，故不建立空闲监听或人为排队唤醒；Goal仍PAUSED，未宣称整个项目完成。旧33620完成事件已handled并指向该修复记录。


### 普通入口主线重新聚焦（2026-11-01）

用户授权提高 v7 智能体与流程能力，拒绝继续对单独案例辅助压分。当前计划见 [v7-end-to-end-communication-20261101.md](v7-end-to-end-communication-20261101.md)。新增保留版本 candidate/v7_bound_check.md 和可选真实绑定自测；不覆盖旧MD、不改v6、不改接受规则。另将不可变材料和完整参考张量共享纳入框架，旧参考兼容、全量比较不变。服务器30项针对性及相关回归通过，尚非GPU优化成功证据。

实际配额释放4,450,402,304B来自765份关闭worker绑定材料与121原canonical归并；XFS块共享18.46GB没有降低配额，不能计入释放。新模型/数据只下载一份，独立依赖环境复用旧Torch/Transformers文件。

香港18:05:25启动 qwen35-original-entry-20261101，controller507450，core bb95052e8ad5e068063fc6475b072f8724b7c0c5ca71ccdd7e4f0abacf3a3778。等待现有公共资产进程完成后自动调用上游Qwen3.5-0.8B双卡训练项目的普通 --intake-only，未提供旧候选、评估器、分组或审查答案。此刻尚非GPU准备/优化。waiting预检后唯一普通监听51672；Goal保持PAUSED。后续先核对实际请求/完整状态与整轮存储，再原评估和预声明两臂各两轮通信证据对照。


香港18:12:52更新：公共权重和数据已完成固定哈希核验；新环境首次导入因继承Miniconda的旧torchvision与Torch2.13不兼容而失败。原错误和首次控制器记录保留，未开始intake或GPU。新环境禁用无关system-site-packages，继续用明确的dev-venv .pth复用Torch/Transformers；accelerate/evaluate等新依赖导入通过，旧环境未改。已启动 qwen35-original-intake-20261101/controller508020，现有普通CLI --intake-only；core仍bb95052e…，唯一新监听50472，旧51672已queued并handled去重。可用23,371,083,776B（约21.77GiB）。v7通用改动提交0d58a5b7；Goal保持PAUSED，后续按真实事件推进。

香港18:32:49：原intake实际发现Parquet启动参数不受支持，却返回ready并要求绕过源码检查，已保留为入口失败而不进入准备。新增独立 `project-intake/v7_entry_check.md`，SHA `bac93bde8ef3d840e450f6807c8d269c83d2c49476dd4a2730a7275b88bcbf70`：完整旧正文+854字符通用入口证据核对，旧MD不覆盖，默认v6不变。模型/工具/输出schema/质量规则未改。公共数据无损转为源码支持的JSON，逐行验证全部文本/顺序/空行；不是手改生成adapter或绕过源码。

同时普通prepare从隐式无限重生成改为一次调用产出一个原controls结果，失败持久保存并返回，只有显式resume才能使用原失败继续；CLI阻止失败进入优化。15项针对性及相关回归通过，无GPU证明。新core `7854d4758f63ce5287b8e7f03d0c4c80ee4e5106056f960c5dc0b22b9a9ea910`，已启动 qwen35-native-preparation-20261101/controller511745，普通intake→evaluator→controls，不提供旧算法/失败审查答案；Goal保持PAUSED，单监听真实事件续接。完整边界与预算见主线文档。

香港19:25:02：上述评估器以语义缺项停止，尚无GPU controls。新普通 `project-readiness` 角色使用独立保留版本 `prompts/project-readiness/v7.md`（SHA `fa43f4d82b490db048d1ede230bfc33b116973167c9737c27f177840780c8a73`），依据已有任务证据分类原缺项，不能修改任务、质量、代码或接受规则；无法解决就保留阻塞。相同证据只保存一次决策，不重复生成直到通过。旧角色MD和默认选择保留。20项针对性准备/CLI/intake测试通过，非GPU证明。

已启动 qwen35-readiness-continuation-20261101/controller95280，普通CLI复用exact旧评估器和原理解，不重生成；只有实际分类全部有定义才执行原controls。新core `26e45f096ad03bb3ba3e2f6b757d382a21ca1c2bd2d500a65cdbb73e7c8a8810`，单监听31988，Goal仍PAUSED。原失败和实际intake读取旧请求/编排协议/provider配置的限制均记录在主线文档，不能称只读初始输入或GPU正确性已成立。

### selection/v7_cost_evidence（2026-11-02）

新增完整独立版本 `src/kernel_optimizer/project/prompts/selection/v7_cost_evidence.md`，SHA `e16a1c2d617e3ecaeb01f2267bff13b4ca1a70becb529aec7696155aa77d605c`。保留旧全文，新增2035字符通用证据与成本推理段落：证据来源、单位和窗口，实际绑定与图内外执行，新计算/派发/同步/存储开销，缺失关联及反证。没有模型、案例、路径、算法答案或硬性采集数量分支，没有改变质量或接受政策。旧selection_prompt.md SHA `9f13a583bf1e45707075e09e074ac42574d01c6f2260a64cdeff24ef34db572a`不变，默认selection仍v6。

该版本依据已闭合0.8B通信对照中的通用推理缺口提出，但不回灌或重跑该案例；目前仅确认完整prefix和既有loader显式选择，尚未获得Agent效果或GPU收益证据。同期通用candidate-check入口修复通过24项CPU回归，最终core `bbb044858e2dbcc16583b5fa0d9dc89f5e2400cba1e11a1b1c86556f4506f4aa`/177files。两臂实测属于旧core8c857且全部拒绝。详细结果、限制及新公共模型容量规划见主线文档，Goal仍PAUSED。
