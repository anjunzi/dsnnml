# Transformer 异常搜索五数组预检样例

更新：2026-10-24。这是 `window-anomaly-search-v1` 数据合同示例，不是训练订单或搜索提交请求。

| 成员 | 形状 | 职责 |
|---|---|---|
| train_windows | `(16,8,3)` | 正常训练窗口，拟合归一化与模型 |
| validation_windows | `(8,8,3)` | 独立正常验证窗口，用于候选选优 |
| calibration_windows | `(8,8,3)` | 独立正常校准窗口，确定阈值 |
| test_windows | `(8,8,3)` | 带标签留出测试，不能参与选优/校准 |
| test_labels | `(8,)` | 0/1正常或异常标签，各4个 |

窗口长度8、三个传感器sensor_1/2/3；全部合成、无量纲，不是实时因果异常检测。
新增验证窗口使用独立随机流，不从校准或测试数组复制；模拟分离仍不证明真实数据来源独立。

使用[统一准备入口](../README.md)生成本机请求后，将 `validation_request.json` 发送到 `POST /datasets/validate`。
请求故意未指定 `hpo`：保留 `SEARCH_PARAMETERS_NOT_PROVIDED` 和来源语义告警，只证明数据合同通过，
不证明搜索候选配置通过。搜索需另按当前接口制定计划及通过门禁；不能挪用普通四数组异常检测生产单。

重建（不训练，不覆盖旧目录）：

```powershell
& .\.venv38\Scripts\python.exe -m scripts.generate_anomaly_search_sample --output-dir .artifact-work\anomaly-search-new
```
