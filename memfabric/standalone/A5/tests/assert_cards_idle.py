import re
import subprocess
import sys
from pathlib import Path


result = subprocess.run(["npu-smi", "info"], check=True, capture_output=True, text=True)
Path(sys.argv[1]).write_text(result.stdout, encoding="utf-8")
for card in map(int, sys.argv[2:]):
    idle = re.search(rf"^\|\s*No running processes found in NPU {card}\s*\|", result.stdout, re.MULTILINE)
    healthy = re.search(rf"^\|\s*{card}\s*\|\s*Ascend\S*\s*\|\s*OK\s*\|", result.stdout, re.MULTILINE)
    if not idle or not healthy:
        raise SystemExit(f"ERROR refusing busy, unhealthy or unrecognized NPU: card={card}; report={sys.argv[1]}")
print(f"IDLE_CHECK_OK cards={sys.argv[2:]}", flush=True)
