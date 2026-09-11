# IQ_dataset

本目录的 **RFUAV IQ 数据不纳入 Git 仓库**（解压后约 36 GB）。

克隆仓库后，在本目录运行：

```bat
python download_rfuav_subset.py
```

数据来源：[Hugging Face kitofrank/RFUAV](https://huggingface.co/datasets/kitofrank/RFUAV)

当前子集类别：`DJIMINI4PRO`、`DJIMAVIC3PRO`、`DJIMINI3`。  
控制台默认读取 `IQ_dataset/RFUAV/<机型>/.../pack*_0-1s.iq`。
