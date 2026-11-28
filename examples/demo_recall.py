"""Gate → RRF → consensus on the real Locus and OMPA adapters.

Requires Locus and OMPA (see requirements-local-brains.txt):

    python -m pip install -r requirements-local-brains.txt
    python examples/demo_recall.py

Uses a temporary fixture vault. Does not call a network.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def main() -> int:
    try:
        from locus import LocusEngine
    except ImportError:
        print(
            "locus is not installed. Path-install jmiaie/locus "
            "(distribution name locus-rag): pip install -r requirements-local-brains.txt",
            file=sys.stderr,
        )
        return 1
    try:
        from cortex.adapters.ompa_engine import OmpaEngineBrain
        from cortex.adapters.locus_engine import LocusEngineBrain
        from cortex.router.router import Router
    except ImportError as e:
        print(f"cortex adapters unavailable: {e}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="cortex-demo-") as raw:
        root = Path(raw)
        vault = root / "vault"
        vault.mkdir()
        note = vault / "acme-auth.md"
        note.write_text(
            "# Acme auth\n\n"
            "The Acme auth system uses signed session tokens stored in the vault.\n",
            encoding="utf-8",
        )
        store = root / "locus-store"
        indexed = LocusEngine(store_path=str(store)).index(vault)
        router = Router({
            "locus": LocusEngineBrain(store_path=str(store)),
            "ompa": OmpaEngineBrain(vault_path=str(vault)),
        })
        try:
            # force_fanout sets cross_reference so consensus runs after RRF.
            resp = router.recall("Acme auth session tokens", gate="force_fanout")
        finally:
            router.close()

        out = {
            "indexed": indexed,
            "intent": resp.intent,
            "gate": {
                "mode": resp.plan.mode,
                "brains": resp.plan.brains,
                "cross_reference": resp.plan.cross_reference,
                "reason": resp.plan.reason,
            },
            "rrf_then_consensus": {
                "result_count": len(resp.results),
                "origins": [r.origin for r in resp.results],
            },
            "consensus": {
                "escalated": resp.escalated,
                "confidence": resp.confidence,
                "corroboration": resp.corroboration,
                "conflicts": resp.conflicts,
            },
            "brains_called": resp.brains_called,
        }
        print(json.dumps(out, default=str, indent=2))
        if resp.plan.mode != "fanout" or not resp.plan.cross_reference:
            print("expected force_fanout plan", file=sys.stderr)
            return 1
        if not isinstance(resp.results, list):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
