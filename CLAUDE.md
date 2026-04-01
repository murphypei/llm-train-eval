# LLM 训练与评测项目 - Claude 开发指南

## 安全规范（重要）

**禁止在代码中硬编码敏感信息**：
- API Key、Token、密码等必须通过 `.env` 文件从环境变量加载
- 使用 `python-dotenv` 库加载环境变量：`load_dotenv()`
- 敏感配置文件必须加入 `.gitignore`
- 日志输出时需脱敏处理，避免打印完整 API Key

## 项目架构原则

**精简高效**：
- 这是 LLM 训练和评测代码库，保持代码简洁、避免过度工程化
- 优先使用现有库（transformers, peft, deepspeed）而非自研实现
- 训练代码关注性能，评测代码关注可扩展性

**代码规范**：
- 遵循 PEP 8 Python 代码规范
- 使用类型注解提高代码可读性
- 复杂逻辑需添加简洁注释说明设计意图

## 训练环境约束

**严禁使用未声明的依赖**：

当前训练环境已通过 `install_deps.sh` 和 `requirements.txt` 固定：

| 组件 | 版本 |
|------|------|
| Python | 3.10 / 3.11 |
| PyTorch | 2.6.0+cu118 |
| CUDA | 11.8 |
| Flash Attention | 2.7.2 |
| Transformers | 5.3.0 |
| DeepSpeed | 0.18.7 |
| PEFT | 0.14.0 |
| BitsAndBytes | 0.45.0 |

**新增依赖处理流程**：
1. 检查目标库是否与上述版本兼容
2. 先在本地测试验证
3. 更新 `requirements.txt` 并标注版本约束
4. 若涉及 CUDA 相关库，需同步更新 `install_deps.sh`
5. **明确告知用户**：新增依赖需要重新部署训练环境

**离线环境注意**：
- 训练服务器为离线环境，依赖通过 `install_deps.sh` 从本地 whl 文件安装
- 不能假设可以通过 pip 直接从 PyPI 安装新包
