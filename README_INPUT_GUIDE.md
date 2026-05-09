# Vidyut 非数据文件打包说明

这个文件夹保留了工程代码、输入卡和脚本（不含运行产生的数据文件）。

## 1. 基本目录

- `Source/`：核心求解器源码（`Evolve.cpp`, `Vidyut.cpp`, `DMD.cpp`, `PotentialSolve.cpp` 等）
- `test/verification/He_RF_1d_light/`：1D He-RF 验证用输入卡与脚本
- 其余 `README.md` / `*.sh` / `*.py`：流程说明与辅助工具

## 2. 常用输入文件与用途

在 `test/verification/He_RF_1d_light/` 下：

- `inputs1d_phase_replace_801_to_850`：相位替换（phase-replace）主输入
- `inputs1d_pure_mlmg_802_to_900`：纯 MLMG 基线输入
- `inputs1d_dmd`：DMD 相关输入
- `inputs1d_pod_*`：POD 训练/预测相关输入

## 3. 输入参数快速说明（常用）

### 时间推进
- `max_step`：最大时间步数（达到即停止）
- `stop_time`：物理时间上限（达到即停止）
- `vidyut.dt`：固定时间步长

### 初值与重启
- `amr.restart=chkXXXXX`：从 checkpoint 重启
- `amr.plot_int / amr.chk_int`：plot/chk 输出频率

### 物理开关
- `vidyut.elecenergy_solve`：是否求解电子能量方程（1 开启）
- `vidyut.pod_enabled`：是否启用 POD

### phase-replace 相关
- `vidyut.phase_replace_potential_enable`：是否启用电势相位替换
- `vidyut.phase_replace_source_cycle`：电势来源周期
- `vidyut.phase_replace_target_cycle`：目标起始周期
- `vidyut.phase_replace_target_cycle_end`：目标结束周期
- `vidyut.phase_replace_skip_potential_solve`：目标周期中是否跳过电势求解（1 跳过）

### 对比输出（物种剖面）
- `vidyut.compare_output_enable`：是否导出对比剖面
- `vidyut.compare_species_ids`：导出的物种编号（如 `2` 对应 `comp_0002`）
- `vidyut.compare_truth_prefix`：导出文件前缀
- `vidyut.truth_output_start / truth_output_stop`：导出步号区间

## 4. 一个最小常用流程（示意）

1. 从 `chk00001` 重启
2. 运行 phase-replace 或 pure-MLMG
3. 设置 `compare_output_enable=1` + `compare_species_ids=2`
4. 仅导出最后 100 步：
   - `truth_output_start = 3023241`
   - `truth_output_stop  = 3023340`
5. 用导出结果做误差与速度对比


