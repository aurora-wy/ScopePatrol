"""脚本共用:定位路径、加载 config.yaml。"""
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent   # pipeline/
REPO_ROOT = PKG_ROOT.parent                          # ScopePatrol/
DATASETS = REPO_ROOT / "cleansight-yolo"             # 数据集根(ModelScope 下载后放这里)
RUNS = PKG_ROOT / "runs"                             # 训练产物
CONFIG_PATH = PKG_ROOT / "config.yaml"


def load_config() -> dict:
    import yaml                                    # 懒加载:纯分析脚本(04 GT 侧)本机可跑
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def install_dataset_path_fix() -> None:
    """让 data.yaml 的 path: . 相对该文件所在目录,而不是进程的当前目录。不改数据集文件。"""
    import os
    import sys
    import ultralytics.data.utils as du

    orig = du.check_det_dataset
    if getattr(orig, "_sp_fixed", False):
        return

    def check_det_dataset(dataset, *args, **kwargs):
        file = Path(str(dataset))
        cwd = os.getcwd()
        if file.suffix in {".yaml", ".yml"} and file.is_file():
            file = file.absolute()
            dataset = str(file)
            os.chdir(file.parent)
        try:
            return orig(dataset, *args, **kwargs)
        finally:
            os.chdir(cwd)

    check_det_dataset._sp_fixed = True
    for mod in list(sys.modules.values()):
        if mod is not None and getattr(mod, "check_det_dataset", None) is orig:
            mod.check_det_dataset = check_det_dataset
