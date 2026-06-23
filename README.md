# 金面沾锡/异物检测工具

这个工具用于 AOI 大图中金面、金手指、打线区的沾锡/异物候选检测。当前版本支持：

- 单张图片检测
- 文件夹批量检测
- 使用 OK 图片降低误报
- GitHub Actions 自动打包 Windows `.exe`

## 不装 Python 的使用方式

1. 把本仓库上传到 GitHub。
2. 打开 GitHub 仓库页面的 `Actions`。
3. 选择 `Build Windows EXE`。
4. 点 `Run workflow`。
5. 等运行完成后，下载 `tin_spot_detector_windows`。
6. 解压后，把待检测图片放进 `input_images` 文件夹。
7. 双击 `run_batch_windows.bat`。
8. 查看 `outputs/batch_summary.csv` 和每张图的标圈结果。

如果后续有 OK 图，把 OK 图放进 `ok_images` 文件夹后再运行。

## 本地有 Python 时

单图：

```bash
python detect_tin_spot.py --image 494.jpg --out outputs --top-k 10
```

批量：

```bash
python detect_tin_spot.py --input-dir input_images --out outputs --top-k 10
```

带 OK 图：

```bash
python detect_tin_spot.py --input-dir input_images --ok-dir ok_images --out outputs --top-k 10
```

## Windows 本地打包

如果 Windows 电脑装了 Python，可以直接运行：

```bat
build_windows.bat
```

生成的 exe 在：

```text
dist\tin_spot_detector.exe
```

## 后续改进路线

- 有大量 OK 图：按产品和 AOI 机台分别整理 OK 图，用 OK 图压低误报。
- 有大量 NG 标注图：可以升级到 YOLO 检测/分割。
- 只有 OK 图但缺陷样本少：可以升级到 Anomalib/PatchCore 异常检测。
