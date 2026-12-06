# A2 / A5 Host VMM demo

一个 Python 脚本，使用 CANN 和驱动的动态库。它在本机的两个进程间共享 2 MiB Host VMM DRAM，并可对同一映射执行双向 64 KiB 搬运与校验。

## 运行

进入本目录，按实际环境加载 CANN。 `--device` 使用物理卡号，脚本仅在 `npu-smi info` 显示该卡健康且空闲时初始化它。

```bash
source /usr/local/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
set -o pipefail
python3 demo.py --device 0 2>&1 | tee vmm-map.log
python3 demo.py --device 0 --copy acl 2>&1 | tee vmm-acl.log
python3 demo.py --device 0 --local --grant-device 2>&1 | tee vmm-grant.log
```

默认进行分配、导出、导入、映射及权限查询。A2 使用 Host ID 和 `NONE` 句柄，A5 使用 NPU ID 和 `FABRIC` 句柄。通过 `--target host|device` 和 `--handle none|fabric` 可覆盖这些选择。 `--grant-device` 会在导入端调用 `halMemSetAccess`，和 `--local` 一起用时则在分配进程调用。

| 参数 | 调用和校验 |
| --- | --- |
| `--copy acl` | 在 ACL stream 上向 HBM 读回并核对，再写回 VMM DRAM，由持有原始 Host 映射的进程核对。 |
| `--copy raw-d2d` | 通过 `rtMemcpyAsyncWithoutCheckKind` 做同样的拷贝对照。 |
| `--copy dma` | 用 `drvMemConvertAddr` 生成描述符，再用 `halMemcpySumbit` 提交并核对结果。 |

每个原生调用都有 `interface=...` 和 `ret=...`。例如 `FAIL role=local interface=halMemSetAccess ret=65534` 指授权调用失败。进程状态用 0 或 1 表示成败，完整返回码保留在日志里。若调用均返回 0 但数据未更新，日志显示 `FAIL stage=verify` 和错误字节数。

## 实测

在两台使用 UB 的 Ascend950DT 上，默认导入与映射通过。分配进程内的 `--local --grant-device --copy acl` 双向校验通过。设备导入后的跨进程 ACL 读回通过，写回接口返回 0，但分配进程的 64 KiB 数据未变，校验失败。设备导入地址的 `--copy dma` 在 `drvMemConvertAddr` 返回 `8`。

A2 先前已验证同样的 Host ID 导入和普通 ACL 拷贝路径。发布时 A2 无健康空闲卡，最终脚本只验证了忙卡退出行为。
