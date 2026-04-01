import os

PROJECT_ROOT = "/Data1/qwh/Front120-VideoScreening"
MODEL_DIR = os.path.join(PROJECT_ROOT, "GroundingDINO")
DATA_BASE_DIR = "/desay_h3c/CX_Collection"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

BOX_THRESHOLD = 0.15
TEXT_THRESHOLD = 0.15
# 格式要求: 全小写, 每个类别以 ". " 分隔, 末尾以 "." 结尾
TEXT_PROMPT = (
    "turnstile gate. ticket barrier. fare gate. subway gate. access gate. "
    "large truck. heavy truck. cargo truck. semi truck. trailer truck. lorry."
)

SAMPLE_INTERVAL_SEC = 2.0
EARLY_STOP = True

LABEL_MAPPING = {
    "turnstile": ["turnstile", "barrier", "fare gate", "subway gate", "access gate"],
    "truck": ["truck", "lorry", "cargo", "semi", "trailer"],
}

LOG_LEVEL = "INFO"
