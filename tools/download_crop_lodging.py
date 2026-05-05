import os
from roboflow import Roboflow

download_dir = r"D:\workspace\crop-lodging-trainer\datasets\crop_lodging_raw"
os.makedirs(download_dir, exist_ok=True)
os.chdir(download_dir)

rf = Roboflow(api_key="OsMSSd4OseZOVaVkXcoT")
project = rf.workspace("vinit-kujur").project("crop_lodging")
version = project.version(1)
dataset = version.download("png-mask-semantic")

print("下载完成。")
print("下载目录：", download_dir)
print("Roboflow 返回目录：", dataset.location)