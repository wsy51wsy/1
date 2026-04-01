import os

PROJECT_ROOT = "/Data1/qwh/Front120-VideoScreening"
# Path to the locally downloaded Qwen3.5-35B-A3B model directory.
# Update this before running start_vllm.sh or download_model.py.
MODEL_PATH = "/path/to/Qwen3.5-35B-A3B"
MODEL_NAME = "Qwen3.5-35B-A3B"
DATA_BASE_DIR = "/desay_h3c/CX_Collection"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

# vLLM 实例端点（模式 A：4 实例 × TP=2，共 8 卡）
VLLM_ENDPOINTS = [
    "http://localhost:8000",
    "http://localhost:8001",
    "http://localhost:8002",
    "http://localhost:8003",
]

# 推理参数
MAX_TOKENS = 64
TEMPERATURE = 0.0

# 置信度阈值：低于此值的帧判定结果视为"否"
CONFIDENCE_THRESHOLD = 30

# 并发控制
MAX_CONCURRENT_PER_ENDPOINT = 16   # 每个 vLLM 实例的最大并发请求数
TCP_CONNECTIONS_PER_ENDPOINT = 32  # 每个 vLLM 实例的 TCP 连接池上限

# 抽帧参数
SAMPLE_INTERVAL_SEC = 2.0
EARLY_STOP = True

LOG_LEVEL = "INFO"
