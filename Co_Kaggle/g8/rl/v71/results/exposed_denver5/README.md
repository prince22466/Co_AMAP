# Exposed Denver5 development evidence

Same stock scenario/date/occupancy/time, 1,160 decisions. This is diagnostic development, not new independent acceptance. Exact original V68 receipt is shared by both selected e119 and rejected-context cc602 comparisons. Both fail the strict per-room maximum gate even though aggregate metrics are slightly lower. [Final readout](../independent_denver2/FINAL_READOUT.md) also quantifies physical inventory accounting.

The [raw transport](evidence/transport.json) stores nine exact original gzip streams in six binary parts, including the shared native room trace and lossless candidate compressed-byte deltas; no numeric re-encoding. Verify/restore with the standard library:
```bash
python evidence/verify_restore.py --unpack restored-exposed
```
The three original receipt files are already visible in their arm directories. To combine with restored raw evidence, copy exact receipts into the corresponding restored directories; the raw and original package mapping hashes verify identity. The [selected runner](run_pair.sh) and [rejected context runner](run_pair_context.sh) reproduce the respective fixed pair with an exact historical source checkout, notebook and new output directory. Original source/harness bytes are retained. The [mapping](../../provenance/exposed_package_mapping.json) covers all 39 original file references.
