# POD 安装包隔离验收

当前候选核对（CLOSE238，2026-11-11）：**冻结候选仍为CLOSE192**。POD原12文件Windows138通过、Linux134通过/4项Windows专属跳过；整单预检、投影/辨识、阶段复用区别、真实测试节点/服务退出、三代恢复及取消通过。本批只从固定归档/wheel解压核验，未安装、部署，也未重跑下方历史POD03c6完整安装态套件。 本轮不扩大接口或执行准入，不安装部署。下方旧候选与通过数均为历史，不授当前完整版本资格；WIN01待审，当前证据和未完成项见[演进计划首节](算法服务演进计划.md)。

用于维护者验证算法源码、wheel、独立安装目录与受控CPU/HTTP测试的一致性，不是正式部署或外部前后端的业务接口。历史POD03c6双平台各152项预检及29项工具/合同专项已通过，生命周期Windows250通过/Linux246通过4项Windows专属跳过，均exit0且完成身份复验；独立回执已生成。完整证据、首轮失败和后续共享影响回归见[当前演进计划](算法服务演进计划.md)。

## 前提与副作用

使用已有Python 3.8 CPU验收环境，准备独立wheel安装目录。工具不联网、不安装或升级依赖，不使用GPU、不部署生产服务；会运行本机最小CPU数值任务、HTTP客户端、取消/失败恢复及受控子进程，产生隔离工作目录和测试报告。只对已审核仓库夹具执行，不是任意第三方测试的安全沙箱。

Windows环境还需允许Python事件循环所需的本机连接；本批受限执行探针在`socketpair → accept`初始化处等待，正常授权环境同一检查通过。应由维护者选择已授权验收环境，不修改算法代码绕过系统限制，也不能把未结束的测试算成通过。

`--work`与`--report`必须全新；不得覆盖历史证据。验收期间不要修改源码、夹具或安装目录。两个选择应使用不同工作/报告路径，按顺序执行，避免进程生命周期测试互相干扰。

## 调用

以下示例中的包和安装目标必须先实际构建/准备；路径不代表现成通过的交付物。Windows PowerShell：

```powershell
& .artifact-work/base03ap-clean-env/Scripts/python.exe -I -B scripts/verify_installed_pod.py --source . --installed .artifact-work/pod03c6-installed-win --wheel .artifact-work/pod03c6-wheel/dsnnml-0.1.16-py3-none-any.whl --work .artifact-work/pod03c6-readiness-win --report .artifact-work/pod03c6-readiness-win.json --suite readiness

& .artifact-work/base03ap-clean-env/Scripts/python.exe -I -B scripts/verify_installed_pod.py --source . --installed .artifact-work/pod03c6-installed-win --wheel .artifact-work/pod03c6-wheel/dsnnml-0.1.16-py3-none-any.whl --work .artifact-work/pod03c6-lifecycle-win --report .artifact-work/pod03c6-lifecycle-win.json --suite lifecycle
```

Linux用现有隔离Python解释器，换成Linux独立安装目录及全新Linux报告目录，其余参数相同。不允许省略`-I`或添加`-O`。相对路径会在切换工作目录前固定。

| 选择 | 内容 | 严格通过条件 |
|---|---|---|
| `readiness`（默认） | 专用数据预检、数值准入、正常投影/辨识生产 | 152个测试、0失败/错误/跳过、退出码0 |
| `lifecycle` | 进程所有权/停止证据、启动许可、事务闭合、重试、取消和连续中断 | 250个测试、0失败/错误；Windows0跳过；Linux仅4个固定Windows Job分配故障跳过；退出码0 |

两套选择有重叠，不把152与250简单相加作为独立覆盖数。测试数量或内容演进时，应审核并更新选择合同，不能降低计数阈值让失败验收变绿。

## 验证内容及报告

1. 全量核对源码、wheel和安装目录算法文件字节，记录wheel及包清单摘要。
2. 复制测试、合同、配置、examples和sample_data到无dsnnml源码的独立夹具目录，记录`fixtures.json`。
3. 检查父解释器及独立解释器加载的算法路径；独立解释器工作目录与spawn测试路径均使用隔离夹具。
4. 运行指定完整选择，拒绝漏测、重复身份、未知平台跳过或错误原因；重新核对夹具、源码、安装及环境元数据。
5. 保存`before.json`、`after.json`、`tests.xml`和最终JSON报告；以真实进程退出码及`status=passed`共同判断。

最终报告的`selection_verified`只表示选择/报告合同匹配；还必须结合`test_exit_code=0`和身份重验。`minimal_cpu_orders_executed`及`original_identification_fitting_executed`仅在完整验收通过时声明为true，false表示未获完整证据，不意味着失败过程中完全没有执行。早期异常可能不产生最终报告，不能把缺报告解释为通过。

前后摘要相等不能排除瞬时修改；安装隔离不等于依赖字节来源批准。通过本专项不表示任意图、任意深度祖先链、大矩阵中断、跨宿主/机器断电或全项目生产发布已验。外部团队仍按HTTP API规范接入，不需要维护该验收工具。
