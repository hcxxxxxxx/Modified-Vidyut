# RHS历史存储实现总结

## 实现概述

成功为Vidyut3D等离子体仿真代码实现了分布式存储多个时间步右端项(RHS)的功能，支持Adams-Bashforth等多步时间积分方法。

## 修改的文件

### 1. Source/Vidyut.H
- **新增成员变量**：
  - `int num_rhs_time_levels`: RHS历史存储层数（默认3层）
  - `Vector<Vector<MultiFab>> rhs_history`: RHS历史数据存储[时间层][AMR层]
  - `Vector<Real> rhs_time_history`: 每个RHS的时间戳
  - `int current_rhs_index`: 循环缓冲区索引

- **新增函数声明**：
  - `void init_rhs_history()`: 初始化RHS历史存储
  - `void store_rhs_at_time(const Vector<MultiFab>& rhs, Real time)`: 存储RHS
  - `const Vector<MultiFab>& get_rhs_at_time_level(int time_level) const`: 获取历史RHS

- **修改函数签名**：
  - `solve_potential()`: 添加了`bool store_rhs_in_history = true`参数

### 2. Source/PotentialSolve.cpp
- **修改函数签名**：添加了新的布尔参数用于控制RHS存储
- **添加RHS存储逻辑**：在`mlmg.solve()`调用前存储RHS到历史缓冲区

### 3. Source/Vidyut.cpp
- **构造函数**：添加`num_rhs_time_levels`参数读取
- **InitData函数**：添加`init_rhs_history()`调用
- **新增函数实现**：
  - `init_rhs_history()`: 初始化循环缓冲区和MultiFab存储
  - `store_rhs_at_time()`: 实现RHS数据和时间戳存储
  - `get_rhs_at_time_level()`: 实现历史数据访问接口

## 技术特性

### 1. 循环缓冲区设计
- 使用循环索引避免数据移动，提高效率
- 支持任意数量的时间层存储
- 自动处理缓冲区溢出

### 2. AMReX兼容性
- 完全兼容AMReX MultiFab分布式存储
- 支持多层AMR网格
- 保持MPI并行性能

### 3. 内存管理
- 初始化时预分配所有存储空间
- 支持动态网格细化
- 正确处理ghost cell复制

### 4. 错误处理
- 参数验证和边界检查
- 时间层有效性验证
- 清晰的错误消息

## 使用方法

### 1. 参数配置
在输入文件中添加：
```
vidyut.num_rhs_time_levels = 3  # 存储3个时间层
```

### 2. 函数调用
```cpp
// 存储RHS（默认行为）
solve_potential(time, Sborder, bc_lo, bc_hi, efield_fc);

// 不存储RHS
solve_potential(time, Sborder, bc_lo, bc_hi, efield_fc, false);

// 获取历史RHS
const Vector<MultiFab>& rhs_prev = get_rhs_at_time_level(1); // 上一时间步
const Vector<MultiFab>& rhs_prev2 = get_rhs_at_time_level(2); // 上上时间步
```

## 应用场景

1. **Adams-Bashforth时间积分**：需要多个历史时间步的RHS
2. **多步预测-校正方法**：使用历史数据进行外推
3. **时间步自适应**：基于历史梯度调整时间步长
4. **数值稳定性分析**：检查RHS变化趋势

## 性能考虑

- **内存开销**：每个时间层需要额外的MultiFab存储空间
- **计算开销**：RHS复制操作，但相对求解器成本很小
- **通信开销**：利用AMReX现有的MPI基础设施，无额外通信
- **扩展性**：完全并行，支持大规模计算

## 向后兼容性

- 所有现有代码无需修改即可工作
- 新参数有合理默认值
- 可通过参数完全禁用历史存储功能

## 下一步扩展

1. 添加RHS历史数据的检查点读写支持
2. 实现基于RHS历史的自适应时间步算法
3. 添加更多的时间积分方案支持
4. 优化内存使用，支持稀疏存储

---
实现完成日期：$(date)
作者：GitHub Copilot