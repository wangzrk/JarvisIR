import os
import json
from tqdm import tqdm
import torch
from src.mrrhf.rlhf_engine import RewardEngine

from ipdb import set_trace
# ===== 手动配置 =====
json_path = "/home/ubuntu/Desktop/JarvisIR/results/JarvisIR/scores_rain.json"   # 原始 JSON（只读）
image_dir_B = "/home/ubuntu/Desktop/JarvisIR/JarvisIR_dataset/OpenReal_80k/test/images/rain"                             # ⚠️ 修改为你的 B 目录路径

# ===== 新增：输出到全新 JSON，避免覆盖原文件 =====
new_json_path = os.path.splitext(json_path)[0] + "_origin.json"
os.makedirs(os.path.dirname(new_json_path), exist_ok=True)
# set_trace()
# 读取原 results（内存里可修改，但不会写回原文件）
with open(json_path, "r") as f:
    results = json.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
reward_engine = RewardEngine(path=os.path.dirname(json_path), writer_config=None, device=device)

for image_name, v in tqdm(results.items(), desc="计算打分(B目录)"):
    # if v.get("score") is not None:  # 已有分数则跳过（保持原逻辑，最小修改）
    #     continue

    # 从 B 目录读取同名文件
    image_path_B = os.path.join(image_dir_B, image_name)
    if not os.path.exists(image_path_B):
        print(f"Warning: {image_path_B} 不存在，跳过")
        continue

    with torch.no_grad():
        score = reward_engine.get_reward(image_path_B, v["response"], passcheck=True)

    # 在内存中更新分数；只写到 new_json_path，不回写 json_path
    results[image_name]["score"] = score
    # torch.cuda.empty_cache()
    # set_trace()

    # 每次写入到新的 JSON，避免破坏原文件
    with open(new_json_path, "w") as fw:
        json.dump(results, fw, indent=2, ensure_ascii=False)

print("✅ 已完成打分，写入新文件:", new_json_path)
