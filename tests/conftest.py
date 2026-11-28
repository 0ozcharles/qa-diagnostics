import sys
from pathlib import Path

# 项目脚本都在根目录，测试直接按模块名导入。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
