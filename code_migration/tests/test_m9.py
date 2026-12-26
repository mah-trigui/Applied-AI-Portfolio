"""Part of the Applied AI Portfolio (code migration / test_m9).

Checks covering code migration equivalence harness (no API).

No real subscriber or network records are used."""
# --- code_migration / test_m9 -----------------------------------
import pytest
from code_migration.src.equivalence import check_pair, run_all
from code_migration.src.legacy_snippets import LEGACY
from code_migration.src.modern_snippets import MODERN


def test_all_pairs_equivalent():
    reply = run_all()
    assert all(v is True or "modern OK" in str(v) for v in reply.values()), reply


def test_wrong_migration_is_rejected():
    # a plausible-but-wrong modern version must FAIL equivalence, proving the
    # harness actually discriminates (not a rubber stamp)
    bad = MODERN["M1_chained_assign"].replace("> 50", "> 40")
    with pytest.raises(AssertionError):
        check_pair("M1_chained_assign", modern_code=bad)


def test_all_legacy_snippets_have_modern():
    assert set(LEGACY) == set(MODERN)


def test_entry_points_defined():
    from code_migration.src.equivalence import ENTRY
    assert set(ENTRY) == set(LEGACY)
