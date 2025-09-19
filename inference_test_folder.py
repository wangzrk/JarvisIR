import os
import glob
import torch
import pyiqa
import numpy as np
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as T


def evaluate_images(ref_dir, eval_dir):
    os.makedirs(eval_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 初始化四个无参考指标模型
    metrics = {
        "musiq": pyiqa.create_metric('musiq', device=device),
        "clipiqa": pyiqa.create_metric('clipiqa', device=device),
        "liqe": pyiqa.create_metric('liqe', device=device),
        "maniqa": pyiqa.create_metric('maniqa', device=device),
    }

    results = {k: [] for k in metrics.keys()}

    # 图像预处理
    transform = T.Compose([
        T.ToTensor(),  # 转为 [0,1], [C,H,W]
    ])

    # 获取 A 目录下的所有文件名
    ref_paths = sorted(glob.glob(os.path.join(ref_dir, '*.png*')))
    filenames = [os.path.basename(p) for p in ref_paths]

    output_file = os.path.join(eval_dir, 'results.txt')

    with open(output_file, 'w', encoding='utf-8') as f:
        # tqdm 进度条
        for fname in tqdm(filenames, desc="Processing images", unit="img"):
            base, ext = os.path.splitext(fname)
            pattern = os.path.join(eval_dir, f"{base}{ext}")
            candidates = glob.glob(pattern)

            if len(candidates) == 0:
                tqdm.write(f"⚠️ 警告: {fname} 在 {eval_dir} 中没有匹配 {base}_0_*{ext} 的文件，跳过。")
                continue

            eval_path = candidates[0]  # 如果有多个，只取第一个
            print(eval_path)
            # 打开并转 tensor
            img = Image.open(eval_path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to(device)  # [1,3,H,W]

            scores = {}
            for name, metric in metrics.items():
                score = metric(img_tensor).item()
                scores[name] = score
                results[name].append(score)

            # 写入单张图片结果
            f.write(f"{os.path.basename(eval_path)}\t" +
                    "\t".join([f"{name}: {scores[name]:.4f}" for name in metrics]) +
                    "\n")

        # 计算均值并写入最后一行
        mean_scores = {name: np.mean(vals) for name, vals in results.items() if len(vals) > 0}
        f.write("Average\t" +
                "\t".join([f"{name}: {mean_scores[name]:.4f}" for name in metrics]) +
                "\n")
        print("Average\t" +
                "\t".join([f"{name}: {mean_scores[name]:.4f}" for name in metrics]) +
                "\n")

    print(f"\n✅ 结果已保存到: {output_file}")


if __name__ == "__main__":
    ref_dir = "/home/ubuntu/Desktop/JarvisIR/JarvisIR_dataset/OpenReal_80k/test/images/rain"   # 参考目录，只用于获取文件名
    eval_dir = "/home/ubuntu/Desktop/JarvisIR/results/JarvisIR/JavisIR_results/rain"  # 实际计算目录
    evaluate_images(ref_dir, eval_dir)
