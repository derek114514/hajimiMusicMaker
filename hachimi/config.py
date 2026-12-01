"""全局路径与常量。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
THIRD_PARTY = ROOT / "third_party"
VOICEBANK = ROOT / "voicebank"
WORK = ROOT / "work"
OUTPUT = ROOT / "output"

VOCODER_CKPT = MODELS / "vocoder" / "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02" / "model.ckpt"
GAME_MODEL = MODELS / "game" / "GAME-1.0-medium" / "model.pt"
GAME_REPO = THIRD_PARTY / "GAME"

# 声码器训练时的参数，不能改
SR = 44100
HOP = 512
N_FFT = 2048
WIN = 2048
N_MELS = 128
FMIN = 40
FMAX = 16000
MEL_FLOOR = -11.5129  # ln(1e-5)，静音帧的取值

THOP = HOP / SR  # 每帧秒数，约 11.6 ms
