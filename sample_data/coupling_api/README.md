# 耦合 API 最小联调样例

`cases.json` 包含四个案例：界面守恒、抽气重分配、多速率对齐、零流量重算门禁。
每项的 `request` 是可直接 POST 的 JSON，`path` 为路径，`expected` 是关键响应断言；
不要把整个案例包装对象当作请求体。

```powershell
& .\.venv38\Scripts\python.exe scripts/verify_coupling_api.py
& .\.venv38\Scripts\python.exe scripts/verify_coupling_api.py --base-url http://127.0.0.1:8080
```

接口同步返回，不创建生产单/Job，也不需要训练数据文件或状态轮询。`recompute` 案例应视为
门禁验证通过，不是物理计算成功；返回数据不可自动传入下游。

单位、尺寸限制、错误和团队分工见 [耦合运算 API 对接指南](../../design/耦合运算API对接指南.md)。
