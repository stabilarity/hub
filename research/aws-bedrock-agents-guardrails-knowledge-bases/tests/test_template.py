import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TEMPLATE = Path(__file__).resolve().parent.parent / "sample" / "infra" / "template.yaml"


def test_cloudformation_template_has_no_lint_errors():
    cfn = Path(sys.executable).with_name("cfn-lint")
    if not cfn.exists() and not shutil.which("cfn-lint"):
        pytest.skip("cfn-lint not installed")
    p = subprocess.run([str(cfn if cfn.exists() else "cfn-lint"), "-r", "us-east-1", "--", str(TEMPLATE)],
                       capture_output=True, text=True)
    assert p.returncode & 2 == 0, p.stdout      # bit 2 = errors; warnings (4) are allowed
