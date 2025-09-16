import torch

# 检查是否可以访问 CUDA
cuda_available = torch.cuda.is_available()

# 打印 CUDA 是否可用
MYLOG(f"CUDA available: {cuda_available}")

if cuda_available:
    # 打印当前 CUDA 版本
    MYLOG(f"CUDA version: {torch.version.cuda}")

    # 打印当前 GPU 设备名称
    MYLOG(f"GPU name: {torch.cuda.get_device_name(0)}")

    # 打印当前 GPU 的总显存和可用显存
    total_memory = torch.cuda.get_device_properties(0).total_memory
    free_memory = torch.cuda.memory_reserved(0)
    MYLOG(f"Total GPU memory: {total_memory / (1024 ** 3):.2f} GB")
    MYLOG(f"Free GPU memory: {free_memory / (1024 ** 3):.2f} GB")
else:
    MYLOG("No CUDA-enabled GPU detected.")
