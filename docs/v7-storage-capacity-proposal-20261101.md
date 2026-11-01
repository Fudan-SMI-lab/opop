# 旧闭合controls冷存档范围与执行记录

2026-11-01 22:40香港终态：下述15份冷存档全部完成，30,485,844,337B原字节由3679块/2,775,525,325B持久编码保留；实际df释放27,694,325,760B，完成可用32,526,852,096B。15份恢复manifest/marker/回执核对、8份共享原件metadata不变、36份保护SHA不变；review `c7058b36d64475e9ddd7a53a6fe4393469bd7d47dab7a1a9e03d3e31bccc212f`。没有本地原始档案传输。旧.pt再次直接读取前，按维护root/RESTORE.md恢复；不要删除保存的chunk。容量恢复后已另行声明一次普通Qwen冻结evaluator controls复验，记录见主线文档。

2026-11-01 22:31香港：用户追问为何停止后，助手纠正了对已有“必要服务器无损冷存储/无人值守推进”授权再次设置确认门槛的做法。并非声称用户新给了另一条明确批准。实际范围缩至下表中15份 `nlink=1` 的闭合参考，共30,485,844,337B；其余8份共享inode参考保持原位，不扩大查找或处理别名。

服务器执行root：`/root/autodl-tmp/dev/storage-audit-20261101/closed-reference-cold`，controller120056，launch `2026-11-01T14:31:05.260173Z`。计划SHA `0a77778a13cd152285e41484a889895dbff47f1f83faff047f44ebbb17b76a53`，36份相关请求、prepared、当前失败记录及先前审查保护。每个原文件完整SHA与原记录核对，分块持久保存后从磁盘重新读取，整文件重建SHA相同才释放原单文件；旧路径相邻 `.cold.json` 指向完整manifest，按root/RESTORE.md恢复后才能再次由旧流程直接读取，不安装伪造.pt。所有模型/源/依赖/接受版本与当前Qwen引用不变。5项恢复/损坏/中断/ENOSPC/硬链接保护测试通过；实际释放空间待完成后df核对。

新增用户约束：全部存档、参考张量、备份及恢复对象只在私有服务器；禁止向本地C盘存放大量文件，不向任何本地磁盘传回原始档案。本地D仅小代码、文档和状态。原提案正文与23条清单保留为历史，不再将其中的“等待批准”当作当前停止条件。

以下为执行前原提案记录：

当前数据盘可用约4.50GiB，已保存的一套完整原参考压缩后实际占用9,527,674,316B。下列23份旧闭合任务controls共48,213,993,689B；它们属于此前要求保护的基线/controls，尚未获准改变保留方式。

提案是在服务器以内容寻址的无损分块存档保存全部原字节，并逐文件重建核验原SHA后才释放原始文件占用。原模型、依赖、源代码、接受版本、指针、决策和日志不动。**这些旧.pt文件需先恢复才能再次由旧流程直接读取**。不会修改旧v6读取代码，也不把小占位文件当作可用参考。

下表来自既有逐文件哈希记录，本轮只核对inode/大小/mtime仍相同；执行前仍须完整重建验证。既有块共享记录显示有重复区域，但本提案尚未构建分块索引，不能保证释放量。未执行迁移、删除、GPU复验或新Agent生成。

服务器完整提案：`/root/autodl-tmp/dev/storage-audit-20261101/closed-reference-cold-proposal/proposal.json`，SHA `b33191d93b79c645de0b2a6a7f89e7a342ff74a2a8cdf0fe35bdff0f37529868`。

| 原始服务器路径 | 字节数 | 原SHA256 |
|---|---:|---|
| /root/autodl-tmp/dev/v6-work/agent-repair-20261021/fresh-final/ddp-communication/preparation/d58173410bdd/controls/reference-rank-0.pt | 2300004481 | 2ffa107e73d13d4e77b861d1a9451996c464b76a84ce211c58b4aa0cb0a5a122 |
| /root/autodl-tmp/dev/v6-work/agent-repair-20261021/fresh-final/ddp-communication/preparation/d58173410bdd/controls/reference-rank-1.pt | 2300004481 | 4d4e40375d202fde8e5e2804bb2922e89b0c0f43f8ec37437da4b0784a09c577 |
| /root/autodl-tmp/dev/v6-work/agent-repair-20261021/fresh-fixed/ddp-communication/preparation/9bfa336cd20c/controls/reference-rank-0.pt | 1991226923 | 6dde73708f58240f868c429ae823a24a5d4b4da6925c7b6bc188e871273bf4b2 |
| /root/autodl-tmp/dev/v6-work/agent-repair-20261021/fresh-fixed/ddp-communication/preparation/9bfa336cd20c/controls/reference-rank-1.pt | 1991226923 | dc4a6503a61c073142e9f613958a1432010397c339704c13a1e577efd07cac88 |
| /root/autodl-tmp/dev/v6-work/evidence-followup-20261021/fresh/ddp-communication/preparation/de30656b8bc1/controls/reference-rank-0.pt | 1991225409 | bc90f34bc8a3343d4d2964f9be97e5856b42c9b3a6bd4f1a902b937e5eed5ce7 |
| /root/autodl-tmp/dev/v6-work/evidence-followup-20261021/fresh/ddp-communication/preparation/de30656b8bc1/controls/reference-rank-1.pt | 1991225409 | aff8e00146194f15f4d2a2be210d95a0e4dbcd0c7a546395686ae8373ff92538 |
| /root/autodl-tmp/dev/v6-work/p5-ddp-communication-a/preparation/e007dbee20ba/controls/reference-rank-0.pt | 1991225473 | d0abd094dc60d8e45d80e6e6de4995c96b45203d36feec1dcaf6ef5c0c2f1301 |
| /root/autodl-tmp/dev/v6-work/p5-ddp-communication-a/preparation/e007dbee20ba/controls/reference-rank-1.pt | 1991225473 | bd33b3a5844384c3d0cfceb47002384d1d8b50323901923bfbd65f1a4161ce7e |
| /root/autodl-tmp/dev/v6-work/post-batch-audit-20261027/evaluator-ab/control/controls/reference-rank-1.pt | 1991216555 | 95c89731547718e961feeef6e8e02a988596a013057787355df046e468d6f962 |
| /root/autodl-tmp/dev/v6-work/post-batch-audit-20261027/evaluator-ab/control/controls/reference-rank-0.pt | 1991216555 | 2d8a26a4cc7ab34310a30d5430871fc87e589e8ced6601248a97f89d50b104b0 |
| /root/autodl-tmp/dev/v6-work/post-batch-audit-20261027/evaluator-ab/treatment/controls/reference-rank-0.pt | 1991225075 | 4f345dc64d9a1f33c347c15c517acb20376d0475b3a23794e46a6c5ab2730d7b |
| /root/autodl-tmp/dev/v6-work/post-batch-audit-20261027/evaluator-ab/treatment/controls/reference-rank-1.pt | 1991225075 | d2a6b7a6ffbe6d5938f51c7eeb8efe537cfa9675b26db290a2490fd09f3c888c |
| /root/autodl-tmp/dev/v6-work/autonomous-cohort-20261027/ddp-communication/preparation/cb458efd8de5/controls/reference-rank-0.pt | 1991201985 | 8a38afcadb368b2a743b53dc6438c044db94be9504b18645d97c8bae5298df98 |
| /root/autodl-tmp/dev/v6-work/autonomous-cohort-20261027/ddp-communication/preparation/cb458efd8de5/controls/reference-rank-1.pt | 1991201985 | 3edecbc1f47762b26aea4c260abcf1c62418e81b799f6504c08da93b7fb102d7 |
| /root/autodl-tmp/dev/v6-work/next-stage-20261027/ddp-raw/preparation/5c00ed1564fc/controls/reference-rank-1.pt | 1991214387 | 935cadf0ff2fea830b0ab992f1d5c064458253ba342cdf05dffd2f9c283337d2 |
| /root/autodl-tmp/dev/v6-work/next-stage-20261027/ddp-raw/preparation/5c00ed1564fc/controls/reference-rank-0.pt | 1991214387 | 2654bd3c94bc99e1ff7d43fcfdda602e1a52a73aad0d515a5cbbd3b3bca77490 |
| /root/autodl-tmp/dev/v6-work/ddp-semantics-20261027/ddp-communication/preparation/f9c4f1e54f3b/controls/reference-rank-1.pt | 1991214707 | 030e91d09d6753770292719bd8dac72b709b51cba250c7e4d0cfc0693214a61c |
| /root/autodl-tmp/dev/v6-work/ddp-semantics-20261027/ddp-communication/preparation/f757eef748c5/controls/reference-rank-1.pt | 1991214707 | 319bb7974363f045ac148b171c35aaae60a1a7a2236ee2a69ccce3e5bb2aa1d5 |
| /root/autodl-tmp/dev/v6-work/ddp-semantics-20261027/ddp-communication/preparation/f757eef748c5/controls/reference-rank-0.pt | 1991215027 | 904bdd3a58736ef2f7aadb86edfdf6a1b41cfb2ad94c53f2fb5f92c1a0f26e49 |
| /root/autodl-tmp/dev/v6-work/ddp-step-followup-20261028/ddp-step-original/preparation/e0c609443afc/controls/reference-rank-1.pt | 1991214515 | b1a93181d73466f7c0b75765578ad201e11e1f90cb985ed5e85731d95fdbe80a |
| /root/autodl-tmp/dev/v6-work/ddp-step-followup-20261028/ddp-step-original/preparation/e0c609443afc/controls/reference-rank-0.pt | 1991214515 | 1b1c2ddc768e6d1651dd2575f4506616fd1126a838bab680566c88e9b67ba49f |
| /root/autodl-tmp/dev/v6-work/fsdp-readiness-followup-20261028/fsdp-original/preparation/2adc444faef9/controls/reference-rank-1.pt | 2890411629 | 0f0983e6999c6bc7dd731f2466e9390d611aef94b7d61e892db8eb4eba7901a9 |
| /root/autodl-tmp/dev/v6-work/fsdp-readiness-followup-20261028/fsdp-original/preparation/2adc444faef9/controls/reference-rank-0.pt | 2890428013 | 04d974679e4c9d1dd57bf8015fb776f0f2b83ec06f5146995795b512dbcae6d3 |

