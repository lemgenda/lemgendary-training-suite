"""Build an onnxruntime-genai INT8 CPU model from ai_helper_lemgend/checkpoints/best.pth."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

SUITE_DIR = Path(__file__).resolve().parents[2]
WORKSPACE = SUITE_DIR.parent
_VENV_PY_REL = Path("Scripts/python.exe") if sys.platform == "win32" else Path("bin/python")
SUITE_PY = SUITE_DIR / ".venv" / _VENV_PY_REL
_GENAI_CANDIDATE = WORKSPACE / "lemgendary-ai-helper" / ".venv" / _VENV_PY_REL
GENAI_PY = _GENAI_CANDIDATE if _GENAI_CANDIDATE.is_file() else Path(sys.executable)
CKPT_PATH = WORKSPACE / "LemGendaryModels" / "ai_helper_lemgend" / "checkpoints" / "best.pth"
OUT_DIR = WORKSPACE / "LemGendaryModels" / "ai_helper_lemgend" / "dist" / "kaggle" / "onnx_genai"


def main() -> None:
    """Merge best.pth via training-suite and build onnxruntime-genai INT8 CPU model."""
    if not CKPT_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ailemgend_hf_") as tmp_hf:
        merge_script = (
            "import sys, torch; "
            "from pathlib import Path; "
            "from transformers import AutoTokenizer; "
            "from models.generic_causal_llm import AIHelperLemGend; "
            "from training.export.llm_exporter import _prepare_unquantized_llm; "
            "ckpt = Path(sys.argv[1]); out_dir = Path(sys.argv[2]); "
            "m = AIHelperLemGend(); "
            "payload = torch.load(ckpt, map_location='cpu', weights_only=False); "
            "sd = payload.get('model_state_dict') or payload.get('model_state') or payload; "
            "m.load_state_dict(sd, strict=False); "
            "merged = _prepare_unquantized_llm(m); "
            "merged.save_pretrained(str(out_dir)); "
            "print('[OK] Merged HF model saved to', out_dir, flush=True)"
        )
        print("Step 1/2: Merging best.pth QLoRA adapters into HF model...", flush=True)
        subprocess.run(
            [str(SUITE_PY), "-c", merge_script, str(CKPT_PATH), tmp_hf],
            cwd=str(SUITE_DIR),
            check=True,
        )

        os.environ["HF_HUB_OFFLINE"] = "1"
        AutoConfig.from_pretrained(
            "Qwen/Qwen2.5-Coder-1.5B-Instruct", local_files_only=True
        ).save_pretrained(tmp_hf)
        cfg_path = Path(tmp_hf) / "config.json"
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not cfg_data.get("rope_scaling"):
            cfg_data["rope_scaling"] = {"rope_type": "default"}
        cfg_path.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")
        tok = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-Coder-1.5B-Instruct", local_files_only=True
        )
        if tok is None:
            raise RuntimeError("Failed to load AutoTokenizer for Qwen/Qwen2.5-Coder-1.5B-Instruct")
        tok.save_pretrained(tmp_hf)

        print("Step 2/2: Building onnxruntime-genai INT8 CPU model...", flush=True)
        offline_env = {**os.environ, "HF_HUB_OFFLINE": "1"}
        subprocess.run(
            [
                str(GENAI_PY),
                "-m",
                "onnxruntime_genai.models.builder",
                "-i",
                tmp_hf,
                "-o",
                str(OUT_DIR),
                "-p",
                "int8",
                "-e",
                "cpu",
            ],
            env=offline_env,
            check=True,
        )

    print(f"[OK] Built onnxruntime-genai INT8 CPU model in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
