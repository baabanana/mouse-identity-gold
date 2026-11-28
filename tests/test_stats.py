import math

import pytest

from idgold import stats


def test_betainc_known_values():
    assert stats.betainc(1, 1, 0.3) == pytest.approx(0.3)
    # I_x(2, 3) = x^2 (6 - 8x + 3x^2)
    for x in (0.1, 0.5, 0.9):
        assert stats.betainc(2, 3, x) == pytest.approx(x**2 * (6 - 8 * x + 3 * x**2), abs=1e-12)
    assert stats.betainc(5, 7, 0.0) == 0.0 and stats.betainc(5, 7, 1.0) == 1.0
    # symmetry
    assert stats.betainc(4, 9, 0.35) == pytest.approx(1 - stats.betainc(9, 4, 0.65), abs=1e-12)


def test_beta_ppf_roundtrip():
    for a, b in ((1, 1), (2, 5), (30, 70), (0.5, 0.5)):
        for p in (0.025, 0.5, 0.975):
            assert stats.betainc(a, b, stats.beta_ppf(p, a, b)) == pytest.approx(p, abs=1e-10)


def test_clopper_pearson_known_values():
    low, high = stats.clopper_pearson(0, 100)
    assert low == 0.0
    assert high == pytest.approx(0.0362, abs=5e-5)
    assert high == pytest.approx(1 - 0.025 ** (1 / 100), abs=1e-9)  # closed form for x = 0
    low, high = stats.clopper_pearson(5, 100)
    assert low == pytest.approx(0.0164, abs=5e-5)
    assert high == pytest.approx(0.1128, abs=5e-5)
    low, high = stats.clopper_pearson(100, 100)
    assert high == 1.0 and low == pytest.approx(0.025 ** (1 / 100), abs=1e-9)
    low, high = stats.clopper_pearson(10, 20)
    assert (low, high) == pytest.approx((0.2720, 0.7280), abs=5e-4)
    low, high = stats.clopper_pearson(1, 1)
    assert (low, high) == pytest.approx((0.025, 1.0), abs=1e-9)


def test_clopper_pearson_large_n_and_errors():
    low, high = stats.clopper_pearson(393, 500)
    assert 0.74 < low < 0.786 < high < 0.83

    def tail(lower_end: bool, k: int, n: int, p: float) -> float:
        terms = range(0, k + 1) if lower_end else range(k, n + 1)
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in terms)

    # definition of the exact interval: each tail probability equals alpha / 2 at the bounds
    assert tail(False, 393, 500, low) == pytest.approx(0.025, abs=1e-9)
    assert tail(True, 393, 500, high) == pytest.approx(0.025, abs=1e-9)
    with pytest.raises(ValueError):
        stats.clopper_pearson(1, 0)
    with pytest.raises(ValueError):
        stats.clopper_pearson(5, 4)


def test_rate_and_format():
    cell = stats.rate(0, 0)
    assert cell["rate"] is None and stats.fmt_rate(cell).startswith("-")
    cell = stats.rate(5, 100)
    assert cell["rate"] == 0.05 and cell["lo"] < 0.05 < cell["hi"]
    assert "5.0%" in stats.fmt_rate(cell) and "5/100" in stats.fmt_rate(cell)
    assert stats.rule_of_three(100) == pytest.approx(0.03)
    assert stats.rule_of_three(0) is None
    assert math.isclose(stats.rate(0, 100)["hi"], 0.0362, abs_tol=5e-5)
