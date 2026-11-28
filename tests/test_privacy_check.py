"""The generic privacy check. Test strings are assembled at run time so this file itself stays clean."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_privacy  # noqa: E402


def dotted(*parts):
    return ".".join(str(p) for p in parts)


def test_private_and_documentation_addresses():
    assert check_privacy.is_private_ip(dotted(10, 1, 2, 3))
    assert check_privacy.is_private_ip(dotted(172, 20, 0, 1))
    assert check_privacy.is_private_ip(dotted(192, 168, 1, 1))
    assert check_privacy.is_private_ip(dotted(100, 70, 1, 1))
    assert not check_privacy.is_private_ip(dotted(192, 0, 2, 5))  # RFC 5737 documentation range
    assert not check_privacy.is_private_ip(dotted(8, 8, 8, 8))


def test_scan_text_finds_paths_emails_and_keys():
    home = "/" + "Users" + "/alice/data"
    mail = "alice" + "@" + "lab.example-university.edu"
    key = "sk-" + "a" * 24
    hits = check_privacy.scan_text(f"a {home}\nb {mail}\nc {key}\nd /" + "home/runner/x\ne " + "maintainers" + "@" + "example.invalid\n", [])
    assert any("personal path" in h for h in hits)
    assert any("email" in h for h in hits)
    assert any("matches" in h for h in hits)
    assert not any(h.startswith("4:") or h.startswith("5:") for h in hits)
