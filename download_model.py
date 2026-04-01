from modelscope import snapshot_download

import config

MODELS = [
    (config.MODEL_NAME, config.MODEL_PATH),
]


# 循环下载模型
for model_id, local_dir in MODELS:
    model_dir = snapshot_download(
        model_id=model_id,
        local_dir=local_dir,
        max_workers=192,  # 线程数，根据你的机器调整
    )
    print(f"{model_id} 已下载到: {model_dir}")