# 编译与运行说明（Vidyut 非数据包）

本文档说明如何在 macOS（zsh）下编译并运行 `He_RF_1d_light` 这个 1D 工况。

## 1. 前置依赖

- C++17 编译器（`clang++` 或 `g++`）
- MPI（例如 OpenMPI，需有 `mpicxx` / `mpirun`）
- BLAS/LAPACK（macOS 可用 Accelerate）
- `make`

> 注：此项目使用 AMReX 的 GNUMake 体系。

## 2. 编译

在项目根目录执行：

```bash
cd /path/to/vidyut_nondata_package_20260509_095527/test/verification/He_RF_1d_light
make -j4
```

编译成功后可执行文件通常为：

- `vidyut1d.gnu.MPI.ex`

## 3. 基本运行

### 3.1 phase-replace 示例

```bash
cd /path/to/vidyut_nondata_package_20260509_095527/test/verification/He_RF_1d_light
mpirun -np 2 ./vidyut1d.gnu.MPI.ex inputs1d_phase_replace_801_to_850
```

### 3.2 pure-MLMG 示例（若该 input 存在）

```bash
cd /path/to/vidyut_nondata_package_20260509_095527/test/verification/He_RF_1d_light
mpirun -np 2 ./vidyut1d.gnu.MPI.ex inputs1d_pure_mlmg_802_to_900
```

## 4. 常用输入参数（覆盖式）

可以在命令行覆盖 input 参数，例如：

```bash
mpirun -np 2 ./vidyut1d.gnu.MPI.ex inputs1d_phase_replace_801_to_850 \
  max_step=3023340 \
  amr.restart=chk00001 \
  vidyut.phase_replace_source_cycle=800 \
  vidyut.phase_replace_target_cycle=801 \
  vidyut.phase_replace_target_cycle_end=820 \
  vidyut.phase_replace_skip_potential_solve=1
```

## 5. 常见问题

- `mpicxx: command not found`：MPI 未安装或未加到 PATH。
- 链接 BLAS/LAPACK 失败：检查系统库配置（macOS 可使用 Accelerate）。
- 运行找不到 checkpoint：确认 `amr.restart` 指向的目录存在。

## 6. 结果对比建议

如果做 phase-replace 与 pure-MLMG 对比，建议统一：

- 相同 `max_step`
- 相同 `amr.restart`
- 相同导出区间（如最后 100 步）

然后比较：

- 总时间（`Total_Time`）
- 电势求解累计时间（若代码中有 `[TIMING] potential_solve_total_wall_time`）
- 物种剖面误差（相对 L2 / Linf）

