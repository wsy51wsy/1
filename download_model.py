from modelscope import snapshot_download

MODELS = [
    ("IDEA-Research/grounding-dino-base", "./GroundingDINO"), 
    # ("AI-ModelScope/dinov3-vitb16-pretrain-lvd1689m", "./dinov3-vitb16-pretrain-lvd1689m"),
    # ("facebook/VGGT-1B", "./VGGT-1B"),
]


# ALLOW_PATTERNS = [
#     "*.safetensors", "*.bin", "*.pt", "*.pth",
#     "*.json", "*.model", "*.txt", "*.md",
#     "*.py", "*.yaml", "*.yml",
#     "*.tiktoken", "*.sentencepiece", "*.spm", "*.vocab", "*.merge", "*.merges",
# ]

# 循环下载模型
for model_id, local_dir in MODELS:
    model_dir = snapshot_download(
        model_id=model_id,
        local_dir=local_dir,
        max_workers=192,  # 线程数，根据你的机器调整
        # allow_patterns=ALLOW_PATTERNS,
    )
    print(f"{model_id} 已下载到: {model_dir}")