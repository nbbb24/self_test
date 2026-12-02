# MemFabric Hybrid A5 独立部署功能测试

使用独立安装的 MemFabric Python wheel 和同次构建的 HYBM AICPU 算子，验证昇腾 A5 上的 BM 拷贝。
主机缓冲区使用 Python 标准库 `ctypes`，运行过程无需导入 PyTorch 或 torch_npu。

2026-12-03 在两台 Ascend950DT 上以 CANN 9.2.1、Python 3.12.16 和
MemFabric Hybrid `origin/standalone@88fc8880` 验证通过。10 组用例共进行 304 次全缓冲区逐字节校验。

| 场景 | DRAM | HBM |
| --- | ---: | ---: |
| 单卡往返，两台机器各一组 | 8 | 8 |
| 同机双卡，两台机器各一组 | 96 | 96 |
| 跨机双向 | 48 | 48 |

每个 rank 分配 1 GiB 内存池。覆盖 4 KiB、64 KiB、1 MiB、4 MiB，单卡检查 H2G/G2H 往返。
双 rank 另外检查两端发起的 H2G、G2H、G2G 推送和拉取，以及每批四段的 H2G。
每个成功 rank 写出 JSON，记录测试项、字节数和 SHA-256，并在清理完成后输出 `ALL_PASS`。
完整的环境版本、逐组结果和产物哈希见 [实测摘要](results/2026-12-03.json)。

## 环境准备

每台机器需要 A5、已配置的 URMA 网络、CANN、Docker 和可用 NPU。已有容器应使用 host 网络，
按物理编号映射测试卡，并映射驱动和 UMMU/UB 设备。两台机器应使用相同版本的 wheel 和 AICPU 算子。
在跨机测试中，两端需要能访问 rank 0 的配置存储端口及其下一个端口，同机测试使用环回地址。

以下命令从本目录执行。`MF_TEST_WORK_DIR` 是可写测试目录。跨机时可使用两台都能访问的共享目录；
使用各自目录时，需要把相同的源码构建产物和私有算子部署到两边。

```bash
export MF_TEST_WORK_DIR=/absolute/path/to/a5-test
export MF_TEST_CONTAINER=mf-sxy
export MF_TEST_PORT=29650
A5_SCRIPTS="$PWD"

# 无现有容器时，填入机器上已经存在的 A5 vllm-ascend 镜像。
bash create_container.sh "$A5_IMAGE" 0 1
```

将待测 MemFabric Hybrid revision 检出到 `$MF_TEST_WORK_DIR/source`。构建脚本使用仓库自带 wrapper，
会清理该检出的 `build/` 和 `output/`。如已有兼容 wheel，可跳过构建并把 wheel 放到工作目录。

```bash
docker exec -e MF_TEST_WORK_DIR="$MF_TEST_WORK_DIR" \
  "$MF_TEST_CONTAINER" bash "$A5_SCRIPTS/build_standalone.sh"

# 设置为上一步生成的实际 wheel 路径。
WHEEL="$MF_TEST_WORK_DIR/source/output/memfabric_hybrid/wheel/<wheel-file>.whl"
docker exec "$MF_TEST_CONTAINER" python3 -m pip install --no-deps --no-compile \
  --target "$MF_TEST_WORK_DIR/python" "$WHEEL"

docker exec -e MF_TEST_WORK_DIR="$MF_TEST_WORK_DIR" \
  "$MF_TEST_CONTAINER" bash "$A5_SCRIPTS/install_private_kernel.sh"
```

安装器用只读 SDK 路径和本次 wheel 自带的算子构建 `$MF_TEST_WORK_DIR/ascend_private`，使用独立的
`ascend_package_load.ini`。工作目录共享时，只需构建和安装一次。使用现有容器时，脚本目录和工作目录
都要在宿主与容器里使用相同的绝对路径。自定义 CANN 根目录可设置 `MF_CANN_ROOT`，并在手动
`docker exec` 的构建或安装命令中通过 `-e MF_CANN_ROOT` 传入。

## 执行

在宿主机执行，脚本在启动前用 `npu-smi info` 核实所选物理卡健康且无运行进程。按场景顺序运行，
并为共享主机上的并发测试分配不同的卡和端口。

```bash
# 每条命令分别用 dram 和 hbm 执行。
bash run.sh single dram 0
bash run.sh same hbm 0 1

# 跨机用例在两台机器各运行一条。RANK0_IP 为第一台机器的 IPv4 地址，两端端口相同。
bash run.sh cross hbm 0 0 "$RANK0_IP"  # 第一台
bash run.sh cross hbm 0 1 "$RANK0_IP"  # 第二台
```

每次调用在 `$MF_TEST_WORK_DIR/results/` 下创建独立目录，保存卡占用快照和每个 rank 的日志、
退出码及 JSON。单卡应得到 4 条成功记录。同机和跨机每个 rank 应得到 24 条记录，两个 rank
都必须退出 0。可在两个 rank 日志中核对 `device_urma kernel json path` 指向私有部署路径，
并在 CANN plog 中核对加载的 `cann-hybm-compat.tar.gz` 来源。

本次设备 URMA 测试使用 64 MiB swap，并启用 DRAM 的 4K 页回退以适配无预留大页的测试机。
可分别通过 `MF_HYBM_URMA_SWAP_SPACE_SIZE`、`MF_HYBM_RDMA_SWAP_SPACE_SIZE` 和
`MF_HYBM_ENABLE_4K_PAGE` 覆盖。若构建机与共享文件服务器的时钟偏差导致 Ninja 反复重新生成
CMake 文件，可向构建容器传入 `-e MF_TEST_SUPPRESS_CMAKE_REGENERATION=1` 后重试。

在测试环境中，默认 DEVICE_RDMA 路径查询到的设备 RoCE 接口数为 0，未能完成多 rank 建链。
归档结果只覆盖 DEVICE_URMA 功能，不含 RoCE、性能及长稳结论。

功能脚本改自 MemFabric Hybrid 的单卡 HBM、同机双卡 DRAM 和跨机 DRAM/HBM examples。
