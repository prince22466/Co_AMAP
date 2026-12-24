# Negative follow-up: frozen learned occupancy veto + experimental safe standby rejoin

This exposed Denver5 replay is **not** a new held-out test or a promoted controller. The combination fails the original objective and strict acceptance conditions. It had 1.741921% lower prefix loss than V68, but 0.568996% higher weighted energy cost, and worsened late-opening room tails (cold 14→15; hot 9→10). Room 47 reaches 297.001709 K, exceeding the measured 297 K limit; the safe rejoin's tank mechanism is intact and the earlier room-70 excursion remains repaired. No room-specific threshold, scoring deadband or test-set tuning was applied.

- [Exact report](README.md) and [comparison](comparison.json)
- [Build/lock receipts](build-receipt.json), [diagnostic lock](diagnostic-lock.json), [release verification](verification.json)
- [Original source](source/) and portable [replay](replay_compose.py)/[offline comparison](compare.py)
- [Setup-only retry](setup-retry.json), sanitized [logs](logs/): zero actions/score before retry; paths only changed.

The exact original handoff (not a reserialized copy) is transported in binary parts of at most 512 KiB. It includes all frozen source/model/notebook bytes and exposed comparator/diagnostic traces, without raw sealed test data or fresh panel outcomes. To verify and restore into a **new directory**, run:

```bash
python verify_package.py --unpack restored-composition-handoff
cd restored-composition-handoff
# Follow the exact reconstruction and offline comparison commands in README.md.
```

The archive SHA-256, individual chunk hashes and every archived member SHA-256 are in [transport-manifest.json](transport-manifest.json). The notebook rebuild and numerical comparison were independently repeated and matched the original bytes. No existing notebook, prior model or original research artifact was changed.
