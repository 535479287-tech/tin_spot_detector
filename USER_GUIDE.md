# 金面沾锡/异物检测工具使用说明

## 单位电脑不装 Python 的使用方式

1. 把本项目上传到 GitHub。
2. 打开仓库里的 `Actions`。
3. 选择 `Build Windows EXE`。
4. 点击 `Run workflow`。
5. 等待构建完成，下载 `tin_spot_detector_windows`。
6. 解压后，把待检测图片放进 `input_images`。
7. 双击 `run_batch_windows.bat`。
8. 查看 `outputs/batch_summary.csv` 和每张图的标圈结果。

如果有 OK 图，把 OK 图放进 `ok_images` 后再运行。

## 批量检测

```bat
tin_spot_detector.exe --input-dir input_images --out outputs --top-k 10
```

带 OK 图：

```bat
tin_spot_detector.exe --input-dir input_images --ok-dir ok_images --out outputs --top-k 10
```

## 输出文件

- `outputs/batch_summary.csv`：批量检测总表。
- `outputs/图片名/图片名_detected.jpg`：标圈图。
- `outputs/图片名/crops/`：候选点局部放大图。

## OK 图建议

不同产品、不同 AOI 机台建议分开整理 OK 图，例如：

```text
ok_images/
  product_A_machine_1/
  product_A_machine_2/
  product_B_machine_1/
```

检测时使用同产品、同机台的 OK 图，能降低光线差异和正常结构造成的误报。
